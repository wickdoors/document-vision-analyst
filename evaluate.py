"""
Script Evaluasi Sistematis & A/B Testing (Modul 10 & Modul 13)
"""

import csv
import json
import time
from pathlib import Path
from PIL import Image
from google.genai import types

from app import analyze_document_pipeline, get_client


def run_baseline_prompt(client, model_name: str, pil_image: Image.Image, question: str) -> dict:
    start_t = time.time()
    prompt = question.strip() or "Ekstrak informasi penting dan buat ringkasan dari gambar dokumen ini."
    resp = client.models.generate_content(
        model=model_name,
        contents=[pil_image, prompt],
        config=types.GenerateContentConfig(temperature=0.2),
    )
    elapsed = round(time.time() - start_t, 2)
    tokens = getattr(getattr(resp, "usage_metadata", None), "total_token_count", 0) or 0
    return {
        "answer": resp.text or "",
        "latency_sec": elapsed,
        "total_tokens": tokens,
    }


def evaluate_dataset(dataset_csv: str, output_csv: str = "hasil_evaluasi_ab.csv", model_name: str = "gemini-2.5-flash"):
    client = get_client()
    rows_out = []

    with open(dataset_csv, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sample_id = row["sample_id"]
            img_path = Path(row["image_path"])
            question = row.get("question", "")
            expected_keyword = row.get("expected_keyword", "").lower().strip()
            is_blurry = row.get("is_blurry", "false").lower() == "true"

            if not img_path.exists():
                print(f"[SKIP] Gambar tidak ditemukan: {img_path}")
                continue

            pil_img = Image.open(img_path)

            res_a = run_baseline_prompt(client, model_name, pil_img, question)
            hit_a = expected_keyword in res_a["answer"].lower() if expected_keyword else True

            res_b = analyze_document_pipeline(client, model_name, pil_img, question)
            combined_b = (res_b["final_answer"] + " " + json.dumps(res_b["extraction"], ensure_ascii=False)).lower()
            hit_b = expected_keyword in combined_b if expected_keyword else True
            unclear_flagged = len(res_b["extraction"].get("unclear_or_missing", [])) > 0

            rows_out.append({
                "sample_id": sample_id,
                "category": row.get("category", "umum"),
                "is_blurry": is_blurry,
                "baseline_hit": hit_a,
                "baseline_latency_sec": res_a["latency_sec"],
                "baseline_tokens": res_a["total_tokens"],
                "pipeline_hit": hit_b,
                "pipeline_unclear_flagged": unclear_flagged,
                "pipeline_latency_sec": res_b["latency_sec"],
                "pipeline_tokens": res_b["total_tokens"],
                "used_fallback": res_b["used_fallback"],
            })
            print(f"[OK] {sample_id} selesai diuji.")

    if not rows_out:
        print("Tidak ada sampel yang berhasil dievaluasi.")
        return

    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    n = len(rows_out)
    acc_a = round(sum(1 for r in rows_out if r["baseline_hit"]) / n * 100, 1)
    acc_b = round(sum(1 for r in rows_out if r["pipeline_hit"]) / n * 100, 1)
    avg_tok_a = round(sum(r["baseline_tokens"] for r in rows_out) / n, 1)
    avg_tok_b = round(sum(r["pipeline_tokens"] for r in rows_out) / n, 1)
    avg_lat_a = round(sum(r["baseline_latency_sec"] for r in rows_out) / n, 2)
    avg_lat_b = round(sum(r["pipeline_latency_sec"] for r in rows_out) / n, 2)

    print("\n=== REKAP EVALUASI A/B TESTING ===")
    print(f"Total Sampel            : {n}")
    print(f"Akurasi Baseline (A)    : {acc_a}% | Latensi: {avg_lat_a}s | Token: {avg_tok_a}")
    print(f"Akurasi Pipeline (B)    : {acc_b}% | Latensi: {avg_lat_b}s | Token: {avg_tok_b}")
    print(f"Delta Akurasi (B - A)   : {round(acc_b - acc_a, 1)}%")
    print(f"Hasil detail disimpan ke: {output_csv}")


if __name__ == "__main__":
    evaluate_dataset("data_uji/template_dataset_uji.csv")