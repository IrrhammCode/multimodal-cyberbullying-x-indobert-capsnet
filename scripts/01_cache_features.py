"""Step 01: Extract and cache IndoBERT, TF-IDF, FastText, and ResNet-50 features."""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.config import (
    BERT_MODEL_NAME,
    CACHE_DIR,
    FASTTEXT_DIM,
    FASTTEXT_MIN_SIMILARITY,
    FASTTEXT_TOPN,
    IMAGE_DIR,
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    MAX_TEXT_LENGTH,
    PROCESSED_DIR,
    SAVED_WEIGHTS_DIR,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    resolve_fasttext_path,
)
from src.preprocessing import FastTextExpander
from src.utils import get_device


class _TextDataset(Dataset):
    def __init__(self, texts: pd.Series) -> None:
        self.texts = [str(item) for item in texts.fillna("")]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> str:
        return self.texts[idx]


class _ImageDataset(Dataset):
    def __init__(
        self,
        filenames: pd.Series,
        image_dir: Path,
        transform: transforms.Compose,
    ) -> None:
        self.filenames = [str(item) for item in filenames.fillna("")]
        self.image_dir = image_dir
        self.transform = transform
        self.zero_tensor = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        filename = self.filenames[idx]
        path = self.image_dir / filename
        if filename and filename != "nan" and path.exists():
            try:
                with Image.open(path) as img:
                    return self.transform(img.convert("RGB")), 1
            except Exception:
                return self.zero_tensor, 0
        return self.zero_tensor, 0


def mean_pooling(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute attention-masked mean pooling over token embeddings."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    denom = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / denom


def extract_sentence_fasttext(text: str, expander: FastTextExpander) -> np.ndarray:
    """Average FastText subword embeddings across words in a document."""
    words = str(text).split()
    if not words or expander.wv is None:
        return np.zeros(FASTTEXT_DIM, dtype=np.float32)

    vectors: list[np.ndarray] = []
    for word in words:
        try:
            vectors.append(expander.wv[word])
        except KeyError:
            continue
    if not vectors:
        return np.zeros(FASTTEXT_DIM, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def extract_all_features(
    split_dir: Path,
    cache_dir: Path,
    image_dir: Path,
    fasttext_path: Path,
    batch_size: int = 128,
) -> None:
    """Extract and serialize all modality features for the 80:10:10 splits."""
    device = get_device()
    cache_dir.mkdir(parents=True, exist_ok=True)
    SAVED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting features using device: {device}")

    dfs = {
        split: pd.read_csv(split_dir / f"{split}.csv")
        for split in ("train", "val", "test")
    }
    for split, df in dfs.items():
        pos = int((df["final_label"] == 1).sum())
        neg = int((df["final_label"] == 0).sum())
        print(f"  {split:5s}: {len(df):,} rows (CB={pos:,}, non-CB={neg:,})")

    labels_payload = {
        split: torch.tensor(df["final_label"].values, dtype=torch.long)
        for split, df in dfs.items()
    }
    torch.save(labels_payload, cache_dir / "labels.pt")

    # FastText expansion + TF-IDF (fit strictly on train split)
    t0 = time.time()
    expander = FastTextExpander(
        model_path=fasttext_path,
        topn=FASTTEXT_TOPN,
        min_similarity=FASTTEXT_MIN_SIMILARITY,
    )
    expanded_texts = {
        split: [
            expander.expand_text_for_tfidf(str(t))
            for t in tqdm(df["cleaned_text"].fillna(""), desc=f"Expand {split}")
        ]
        for split, df in dfs.items()
    }

    vectorizer = TfidfVectorizer(
        ngram_range=TFIDF_NGRAM_RANGE,
        max_features=TFIDF_MAX_FEATURES,
        sublinear_tf=True,
        min_df=2,
    )
    x_tr_tf = vectorizer.fit_transform(expanded_texts["train"])
    x_va_tf = vectorizer.transform(expanded_texts["val"])
    x_te_tf = vectorizer.transform(expanded_texts["test"])

    torch.save(
        {
            "train": torch.from_numpy(x_tr_tf.toarray()).float(),
            "val": torch.from_numpy(x_va_tf.toarray()).float(),
            "test": torch.from_numpy(x_te_tf.toarray()).float(),
            "vocab_size": len(vectorizer.vocabulary_),
        },
        cache_dir / "tfidf_features.pt",
    )
    with (SAVED_WEIGHTS_DIR / "tfidf_vectorizer.pkl").open("wb") as handle:
        pickle.dump(vectorizer, handle)
    print(f"[OK] Saved TF-IDF features in {time.time() - t0:.2f}s")

    # FastText 300-d sentence vectors
    t0 = time.time()
    ft_payload = {
        split: torch.from_numpy(
            np.stack([extract_sentence_fasttext(t, expander) for t in df["cleaned_text"].fillna("")])
        ).float()
        for split, df in dfs.items()
    }
    torch.save(ft_payload, cache_dir / "fasttext_features.pt")
    print(f"[OK] Saved FastText features in {time.time() - t0:.2f}s")

    # IndoBERT 768-d mean-pooled representations
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    bert_model = AutoModel.from_pretrained(BERT_MODEL_NAME).to(device).eval()

    bert_payload: dict[str, torch.Tensor] = {}
    for split, df in dfs.items():
        loader = DataLoader(_TextDataset(df["cleaned_text"]), batch_size=batch_size, shuffle=False)
        chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for batch_texts in tqdm(loader, desc=f"IndoBERT {split}"):
                encoded = tokenizer(
                    list(batch_texts),
                    padding=True,
                    truncation=True,
                    max_length=MAX_TEXT_LENGTH,
                    return_tensors="pt",
                ).to(device)
                outputs = bert_model(**encoded)
                pooled = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
                chunks.append(pooled.cpu())
        bert_payload[split] = torch.cat(chunks, dim=0).float()

    torch.save(bert_payload, cache_dir / "indobert_embeddings.pt")
    print(f"[OK] Saved IndoBERT embeddings in {time.time() - t0:.2f}s")

    # ResNet-50 2048-d visual features and presence masks
    t0 = time.time()
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
    resnet.fc = torch.nn.Identity()
    img_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(IMAGE_MEAN), std=list(IMAGE_STD)),
        ]
    )

    feat_payload: dict[str, torch.Tensor] = {}
    mask_payload: dict[str, torch.Tensor] = {}
    for split, df in dfs.items():
        loader = DataLoader(
            _ImageDataset(df["filename"], image_dir, img_transform),
            batch_size=batch_size,
            shuffle=False,
        )
        feat_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for imgs, masks in tqdm(loader, desc=f"ResNet-50 {split}"):
                feat_chunks.append(resnet(imgs.to(device)).cpu())
                mask_chunks.append(masks)
        feat_payload[split] = torch.cat(feat_chunks, dim=0).float()
        mask_payload[split] = torch.cat(mask_chunks, dim=0).bool()

    torch.save({"features": feat_payload, "masks": mask_payload}, cache_dir / "resnet_embeddings.pt")
    print(f"[OK] Saved ResNet-50 features in {time.time() - t0:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache multimodal features.")
    parser.add_argument("--split-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--image-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--fasttext-path", type=Path, default=resolve_fasttext_path())
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    extract_all_features(
        split_dir=args.split_dir,
        cache_dir=args.cache_dir,
        image_dir=args.image_dir,
        fasttext_path=args.fasttext_path,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
