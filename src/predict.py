import json
import argparse
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os


def bio_to_spans(text, offsets, label_ids, confidences=None, min_confidence=0.0):
    spans = []
    current_label = None
    current_start = None
    current_end = None
    current_min_conf = 1.0

    for idx, ((start, end), lid) in enumerate(zip(offsets, label_ids)):
        if start == 0 and end == 0:
            continue

        # Check confidence if provided
        conf = confidences[idx] if confidences is not None else 1.0
        if conf < min_confidence:
            # Skip low confidence predictions
            if current_label is not None:
                spans.append((current_start, current_end, current_label, current_min_conf))
                current_label = None
            continue

        label = ID2LABEL.get(int(lid), "O")
        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label, current_min_conf))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)
        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label, current_min_conf))
            current_label = ent_type
            current_start = start
            current_end = end
            current_min_conf = conf
        elif prefix == "I":
            if current_label == ent_type:
                current_end = end
                current_min_conf = min(current_min_conf, conf)
            else:
                if current_label is not None:
                    spans.append((current_start, current_end, current_label, current_min_conf))
                current_label = ent_type
                current_start = start
                current_end = end
                current_min_conf = conf

    if current_label is not None:
        spans.append((current_start, current_end, current_label, current_min_conf))

    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--confidence_threshold", type=float, default=0.0,
                    help="Minimum confidence threshold for predictions (0.0-1.0). Default 0.0 means no filtering.")
    ap.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj["text"]
            uid = obj["id"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits[0]

                if args.confidence_threshold > 0.0:
                    # Get probabilities using softmax for confidence filtering
                    probs = F.softmax(logits, dim=-1)
                    max_probs, pred_ids = torch.max(probs, dim=-1)
                    pred_ids = pred_ids.cpu().tolist()
                    confidences = max_probs.cpu().tolist()
                else:
                    # Original behavior: no confidence filtering
                    pred_ids = logits.argmax(dim=-1).cpu().tolist()
                    confidences = None

            spans = bio_to_spans(text, offsets, pred_ids, confidences=confidences,
                                min_confidence=args.confidence_threshold)
            ents = []
            for span in spans:
                if len(span) == 4:  # (start, end, label, confidence)
                    s, e, lab, conf = span
                else:  # fallback for old format
                    s, e, lab = span
                ents.append(
                    {
                        "start": int(s),
                        "end": int(e),
                        "label": lab,
                        "pii": bool(label_is_pii(lab)),
                    }
                )
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Wrote predictions for {len(results)} utterances to {args.output}")


if __name__ == "__main__":
    main()
