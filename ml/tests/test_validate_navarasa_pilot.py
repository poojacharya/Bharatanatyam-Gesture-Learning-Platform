import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from PIL import Image

from ml.validate_navarasa_pilot import validate_dataset


class ValidateNavarasaPilotTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.dataset_dir = self.root / "dataset"
        self.dataset_dir.mkdir()
        self.output_dir = self.root / "reports"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def make_image(self, relative_path, color):
        path = self.dataset_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), color).save(path, format="PNG")
        return path

    def make_record(self, sample_id="s-001", source_file="images/a.png", **updates):
        return {
            "sample_id": sample_id,
            "performer_id": "p-001",
            "performer_id_verified": "true",
            "performer_id_source": "consent_registry_verified",
            "session_id": "session-001",
            "clip_id": "clip-001",
            "source_group_id": "source-001",
            "source_file": source_file,
            "media_type": "image",
            "frame_number": "",
            "timestamp_ms": "",
            "timestamp_end_ms": "",
            "rasa_label": "Shringara",
            "annotator_id": "ann-001",
            "annotation_status": "adjudicated",
            "expert_review_status": "confirmed",
            "consent_status": "approved_internal_and_features",
            "consent_record_ref": "consent-001",
            "capture_date": "2026-12-10",
            "camera_conditions": json.dumps(
                {
                    "resolution": "1920x1080",
                    "fps": 30,
                    "camera_angle": "eye_level",
                    "lighting_setup": "soft_front_light",
                }
            ),
            "face_visibility_status": "full",
            "feature_extraction_status": "not_run",
            "duplicate_group_id": "",
            "split": "unassigned",
            "rubric_version": "draft-0.1",
            "notes": "",
            **updates,
        }

    def write_csv(self, rows, path=None, fieldnames=None):
        metadata_path = path or self.root / "metadata.csv"
        if fieldnames is None:
            fieldnames = list(rows[0].keys()) if rows else []
        with metadata_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return metadata_path

    def run_validation(self, metadata_path, near_duplicates=False):
        return validate_dataset(
            self.dataset_dir,
            metadata_path,
            self.output_dir,
            near_duplicates=near_duplicates,
        )

    def test_valid_metadata_writes_report_and_machine_summaries(self):
        self.make_image("images/a.png", (200, 200, 200))
        metadata = self.write_csv([self.make_record()])

        summary = self.run_validation(metadata)

        self.assertEqual(summary["issues"]["error_count"], 0)
        self.assertFalse(summary["split_generated"])
        self.assertEqual(summary["class_counts"]["Shringara"], 1)
        self.assertTrue(
            (self.output_dir / "navarasa_pilot_validation_report.md").is_file()
        )
        self.assertTrue(
            (self.output_dir / "navarasa_pilot_validation_inventory.csv").is_file()
        )

    def test_missing_metadata_fields_are_reported(self):
        self.make_image("images/a.png", (200, 200, 200))
        record = self.make_record()
        record.pop("session_id")
        metadata = self.write_csv([record])

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("missing_required_field", codes)
        self.assertIn("missing_session_id", codes)

    def test_invalid_rasa_label_is_an_error(self):
        self.make_image("images/a.png", (200, 200, 200))
        metadata = self.write_csv(
            [self.make_record(rasa_label="GenericHappy")]
        )

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("invalid_rasa_label", codes)

    def test_duplicate_sample_ids_are_an_error(self):
        self.make_image("images/a.png", (200, 200, 200))
        self.make_image("images/b.png", (20, 20, 20))
        metadata = self.write_csv(
            [
                self.make_record(sample_id="same", source_file="images/a.png"),
                self.make_record(sample_id="same", source_file="images/b.png"),
            ]
        )

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("duplicate_sample_id", codes)

    def test_missing_image_file_is_reported(self):
        metadata = self.write_csv(
            [self.make_record(source_file="images/missing.png")]
        )

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("missing_source_file", codes)

    def test_corrupted_image_is_reported(self):
        broken_image = self.dataset_dir / "images" / "broken.png"
        broken_image.parent.mkdir(parents=True)
        broken_image.write_bytes(b"not an image")
        metadata = self.write_csv(
            [self.make_record(source_file="images/broken.png")]
        )

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("corrupt_or_unreadable_image", codes)

    def test_exact_duplicates_and_conflicting_labels_are_flagged(self):
        original = self.make_image("images/one.png", (120, 80, 40))
        duplicate = self.dataset_dir / "images" / "two.png"
        shutil.copyfile(original, duplicate)
        metadata = self.write_csv(
            [
                self.make_record(
                    sample_id="one",
                    source_file="images/one.png",
                    rasa_label="Shringara",
                    split="train",
                ),
                self.make_record(
                    sample_id="two",
                    source_file="images/two.png",
                    rasa_label="Raudra",
                    performer_id="p-002",
                    session_id="session-002",
                    clip_id="clip-002",
                    source_group_id="source-002",
                    split="test",
                ),
            ]
        )

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("duplicate_group_label_conflict", codes)
        self.assertIn("duplicate_group_split_leakage", codes)
        group_file = self.output_dir / "navarasa_pilot_validation_duplicate_groups.csv"
        with group_file.open(encoding="utf-8", newline="") as handle:
            groups = list(csv.DictReader(handle))
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["potential_label_conflict"], "True")

    def test_optional_near_duplicate_search_finds_candidates(self):
        self.make_image("images/white.png", (255, 255, 255))
        self.make_image("images/gray.png", (200, 200, 200))
        metadata = self.write_csv(
            [
                self.make_record(
                    sample_id="white",
                    source_file="images/white.png",
                    performer_id="p-001",
                ),
                self.make_record(
                    sample_id="gray",
                    source_file="images/gray.png",
                    performer_id="p-002",
                    session_id="session-002",
                    clip_id="clip-002",
                    source_group_id="source-002",
                ),
            ]
        )

        summary = self.run_validation(metadata, near_duplicates=True)

        self.assertTrue(summary["near_duplicate_search_enabled"])
        self.assertGreater(
            next(
                item["value"]
                for item in summary["duplicate_statistics"]
                if item["metric"] == "near_duplicate_candidate_pair_count"
            ),
            0,
        )

    def test_missing_performer_id_blocks_independent_split_claim(self):
        self.make_image("images/a.png", (200, 200, 200))
        metadata = self.write_csv(
            [self.make_record(performer_id="", performer_id_verified="false")]
        )

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("missing_performer_id", codes)
        self.assertFalse(summary["verified_performer_count"])
        self.assertIn(
            "performer_independence_not_established",
            codes,
        )

    def test_insufficient_performers_are_reported_per_class(self):
        self.make_image("images/a.png", (200, 200, 200))
        self.make_image("images/b.png", (20, 20, 20))
        metadata = self.write_csv(
            [
                self.make_record(sample_id="one", source_file="images/a.png"),
                self.make_record(
                    sample_id="two",
                    source_file="images/b.png",
                    performer_id="p-002",
                    session_id="session-002",
                    clip_id="clip-002",
                    source_group_id="source-002",
                ),
            ]
        )

        summary = self.run_validation(metadata)

        adbhuta = next(
            row
            for row in summary["class_split_feasibility"]
            if row["rasa_label"] == "Adbhuta"
        )
        self.assertEqual(adbhuta["split_status"], "insufficient_performers")
        self.assertIn(
            "class_has_few_independent_performers",
            {issue["code"] for issue in summary["issues"]["items"]},
        )

    def test_invalid_consent_and_annotation_statuses_are_reported(self):
        self.make_image("images/a.png", (200, 200, 200))
        metadata = self.write_csv(
            [
                self.make_record(
                    annotation_status="invented_status",
                    consent_status="not_consented",
                )
            ]
        )

        summary = self.run_validation(metadata)

        codes = {issue["code"] for issue in summary["issues"]["items"]}
        self.assertIn("invalid_annotation_status", codes)
        self.assertIn("invalid_consent_status", codes)

    def test_performer_crossing_assigned_splits_is_an_error(self):
        self.make_image("images/a.png", (200, 200, 200))
        self.make_image("images/b.png", (20, 20, 20))
        metadata = self.write_csv(
            [
                self.make_record(
                    sample_id="train-sample",
                    source_file="images/a.png",
                    split="train",
                ),
                self.make_record(
                    sample_id="test-sample",
                    source_file="images/b.png",
                    split="test",
                    session_id="session-002",
                    clip_id="clip-002",
                    source_group_id="source-002",
                ),
            ]
        )

        summary = self.run_validation(metadata)

        self.assertIn(
            "group_split_leakage",
            {issue["code"] for issue in summary["issues"]["items"]},
        )

    def test_jsonl_metadata_is_supported(self):
        self.make_image("images/a.png", (200, 200, 200))
        metadata = self.root / "metadata.jsonl"
        record = self.make_record()
        record["camera_conditions"] = json.loads(record["camera_conditions"])
        metadata.write_text(json.dumps(record) + "\n", encoding="utf-8")

        summary = self.run_validation(metadata)

        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(summary["issues"]["error_count"], 0)


if __name__ == "__main__":
    unittest.main()
