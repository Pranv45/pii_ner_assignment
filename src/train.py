import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset import PIIDataset, collate_batch
from labels import LABELS
from model import create_model


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 60)
    print("Starting Training")
    print("=" * 60)
    print(f"Device: {args.device}")
    print(f"Model: {args.model_name}")
    print(f"Training file: {args.train}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Max length: {args.max_length}")
    print(f"Output directory: {args.out_dir}")
    print("=" * 60)

    print("\n[1/4] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    print("✓ Tokenizer loaded")

    print("\n[2/4] Loading and processing training dataset...")
    train_ds = PIIDataset(args.train, tokenizer, LABELS, max_length=args.max_length, is_train=True)
    print(f"✓ Dataset loaded: {len(train_ds)} examples")

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_token_id=tokenizer.pad_token_id),
    )
    print(f"✓ DataLoader created: {len(train_dl)} batches per epoch")

    print("\n[3/4] Initializing model...")
    model = create_model(args.model_name)
    model.to(args.device)
    model.train()
    print(f"✓ Model initialized and moved to {args.device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_dl) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    print(f"✓ Optimizer and scheduler configured (total steps: {total_steps})")

    print("\n[4/4] Starting training...")
    print("=" * 60)

    for epoch in range(args.epochs):
        print(f"\n>>> Epoch {epoch+1}/{args.epochs} <<<")
        running_loss = 0.0
        batch_count = 0

        for batch in tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs}"):
            input_ids = torch.tensor(batch["input_ids"], device=args.device)
            attention_mask = torch.tensor(batch["attention_mask"], device=args.device)
            labels = torch.tensor(batch["labels"], device=args.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            batch_count += 1

        avg_loss = running_loss / max(1, len(train_dl))
        print(f"\n✓ Epoch {epoch+1} completed!")
        print(f"  Average loss: {avg_loss:.4f}")
        print(f"  Batches processed: {batch_count}")

    print("\n" + "=" * 60)
    print("Training completed! Saving model...")
    print("=" * 60)

    model.save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    print(f"\n✓ Model and tokenizer saved to {args.out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
