import csv
import random
import shutil
from pathlib import Path
from typing import Optional


class DatasetSelector:
    """Select random documents, filter questions, copy PDFs."""

    def __init__(self, data_dir: str, pdf_dir: str, dataset_name: str,
                 candidates_csv: str, questions_csv: str,
                 n_select: int = 100, n_questions: int = 5,
                 exclude_csvs: Optional[list] = None):
        self.data_dir = Path(data_dir)
        self.pdf_dir = Path(pdf_dir)
        self.dataset_name = dataset_name
        self.candidates_csv = Path(candidates_csv)
        self.questions_csv = Path(questions_csv)
        self.n_select = n_select
        self.n_questions = n_questions
        self.exclude_csvs = [Path(p) for p in (exclude_csvs or [])]

        self.sel_dir = self.data_dir / "selections" / dataset_name
        self.output_csv = self.sel_dir / f"fin_docs_{dataset_name}_selection.csv"
        self.output_qa_csv = self.sel_dir / f"fin_qa_{dataset_name}.csv"
        self.output_pdf_dir = self.sel_dir / f"fin_docs_{dataset_name}"

    def run(self) -> dict:
        # 1. Load exclude docs
        exclude_docs = set()
        for exc_csv in self.exclude_csvs:
            if exc_csv.exists():
                with open(exc_csv) as f:
                    exclude_docs |= {row["doc_name"] for row in csv.DictReader(f)}
                print(f"Excluded from {exc_csv.name}: {len(exclude_docs)} docs (cumulative)")
            else:
                print(f"Skipped (not found): {exc_csv.name}")

        # 2. Load candidates, filter excluded
        with open(self.candidates_csv) as f:
            all_docs = list(csv.DictReader(f))

        candidates = [d for d in all_docs if d["doc_name"] not in exclude_docs]
        print(f"\nTotal (5+ questions): {len(all_docs)}")
        print(f"Excluded: {len(exclude_docs)}")
        print(f"Candidates: {len(candidates)}")

        # 3. Random sample
        selected = sorted(random.sample(candidates, self.n_select), key=lambda d: d["doc_name"])
        print(f"Selected: {len(selected)} docs")

        # 4. Write doc-selection CSV
        self.sel_dir.mkdir(parents=True, exist_ok=True)
        with open(self.output_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["doc_name", "question_count"])
            w.writeheader()
            w.writerows(selected)
        print(f"Doc-selection written: {self.output_csv}")

        # 5. Filter & write questions
        selected_names = {d["doc_name"] for d in selected}

        with open(self.questions_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="|")
            all_questions = list(reader)

        question_counts = {}
        filtered_questions = []
        for q in all_questions:
            doc = q["doc_name"]
            if doc not in selected_names:
                continue
            question_counts[doc] = question_counts.get(doc, 0) + 1
            if question_counts[doc] <= self.n_questions:
                filtered_questions.append(q)

        fieldnames = ["doc_name", "q_uid", "question", "answer_1", "answer_2"]
        with open(self.output_qa_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="|")
            w.writeheader()
            w.writerows(filtered_questions)

        docs_with_fewer = [d for d in selected_names if question_counts.get(d, 0) < self.n_questions]
        print(f"Questions written: {len(filtered_questions)} ({len(selected_names)} docs x max {self.n_questions}) -> {self.output_qa_csv}")
        if docs_with_fewer:
            print(f"Warning: {len(docs_with_fewer)} docs with fewer than {self.n_questions} questions: {sorted(docs_with_fewer)}")

        # 6. Copy PDFs
        self.output_pdf_dir.mkdir(parents=True, exist_ok=True)
        copied, missing = 0, []
        for d in selected:
            src = self.pdf_dir / (d["doc_name"] + ".pdf")
            if src.exists():
                shutil.copy2(src, self.output_pdf_dir / src.name)
                copied += 1
            else:
                missing.append(d["doc_name"])

        print(f"Copied: {copied} PDFs -> {self.output_pdf_dir}")
        if missing:
            print(f"Missing: {missing}")

        return {"selected": len(selected), "questions": len(filtered_questions)}
