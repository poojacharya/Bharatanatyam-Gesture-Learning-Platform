import csv
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image

from ml.collection_app import repository, service


class CollectionAppTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.workspace = service.create_workspace(self.root / "workspaces", "Pilot A")
        self.workspace_path = Path(self.workspace["path"])

    def tearDown(self):
        self.temporary_directory.cleanup()

    @staticmethod
    def image_bytes(color=(80, 120, 160)):
        buffer = io.BytesIO()
        Image.new("RGB", (24, 24), color).save(buffer, format="PNG")
        return buffer.getvalue()

    def import_one(
        self,
        *,
        color=(80, 120, 160),
        consent_status="approved_internal_and_features",
        consent_record_ref="consent-ref-1",
    ):
        return service.import_images(
            self.workspace_path,
            [("original.png", self.image_bytes(color))],
            {
                "performer_id": "p_4f81a2c0",
                "performer_id_verified": True,
                "session_id": "s_28c41fd0",
                "clip_id": "clip_01",
                "source_group_id": "src_01",
                "capture_date": "2026-12-12",
                "camera_conditions": {
                    "resolution": "1920x1080",
                    "camera_angle": "eye_level",
                    "lighting_setup": "soft_front_light",
                },
                "consent_status": consent_status,
                "consent_record_ref": consent_record_ref,
                "consent_recorded_by": "ann_13ab82ef",
            },
        )

    def annotate(self, sample_id, *, ambiguous=False, label="Karuna"):
        service.annotate_sample(
            self.workspace_path,
            sample_id,
            annotator_id="ann_13ab82ef",
            rasa_label=label,
            annotation_status="adjudicated",
            expert_review_status="confirmed",
            ambiguous=ambiguous,
            notes="Teacher-reviewed pilot annotation.",
            rubric_version="draft-0.1",
        )

    def test_import_creates_stable_sample_metadata_and_preserves_bytes(self):
        original_bytes = self.image_bytes((20, 70, 130))

        result = service.import_images(
            self.workspace_path,
            [("performer-name_original.png", original_bytes)],
            {
                "performer_id": "p_4f81a2c0",
                "performer_id_verified": False,
                "session_id": "s_28c41fd0",
                "capture_date": "2026-12-12",
                "camera_conditions": {"camera_angle": "eye_level"},
                "consent_status": "approved_internal",
                "consent_record_ref": "separate-ref",
                "consent_recorded_by": "ann_13ab82ef",
            },
        )

        self.assertEqual(len(result["imported"]), 1)
        sample_id = result["imported"][0]["sample_id"]
        sample = repository.list_samples(
            self.workspace_path / repository.DATABASE_NAME
        )[0]
        stored_path = self.workspace_path / sample["source_file"]
        self.assertEqual(stored_path.read_bytes(), original_bytes)
        self.assertEqual(sample["sample_id"], sample_id)
        self.assertEqual(sample["image_format"], "PNG")
        self.assertEqual(sample["performer_id_source"], "unknown")
        self.assertNotEqual(stored_path.name, "performer-name_original.png")

    def test_duplicate_import_is_reported_without_adding_a_second_sample(self):
        image = self.image_bytes()
        first = service.import_images(
            self.workspace_path, [("one.png", image)], self.import_metadata()
        )
        second = service.import_images(
            self.workspace_path, [("renamed.png", image)], self.import_metadata()
        )

        self.assertEqual(len(first["imported"]), 1)
        self.assertEqual(second["imported"], [])
        self.assertEqual(
            second["duplicates"][0]["sample_id"],
            first["imported"][0]["sample_id"],
        )
        self.assertEqual(
            len(repository.list_samples(self.workspace_path / repository.DATABASE_NAME)),
            1,
        )

    def test_import_rejects_images_without_approved_internal_consent(self):
        metadata = self.import_metadata(consent_status="pending")
        with self.assertRaisesRegex(ValueError, "only be imported after consent"):
            service.import_images(
                self.workspace_path,
                [("pending.png", self.image_bytes())],
                metadata,
            )
        self.assertEqual(
            repository.list_samples(self.workspace_path / repository.DATABASE_NAME),
            [],
        )

    def test_approved_consent_update_requires_separate_record_reference(self):
        sample_id = self.import_one()["imported"][0]["sample_id"]
        with self.assertRaisesRegex(ValueError, "requires a pseudonymous reference"):
            service.update_consent(
                self.workspace_path,
                sample_id,
                "approved_internal",
                "",
                "ann_13ab82ef",
            )

    def test_annotation_updates_are_append_only_and_visible_as_current_state(self):
        sample_id = self.import_one()["imported"][0]["sample_id"]

        service.annotate_sample(
            self.workspace_path,
            sample_id,
            annotator_id="ann_13ab82ef",
            rasa_label=None,
            annotation_status="needs_expert",
            expert_review_status="pending",
            ambiguous=True,
            notes="Boundary case; please review.",
            rubric_version="draft-0.1",
        )
        self.annotate(sample_id, label="Bhayanaka")

        sample = repository.list_samples(
            self.workspace_path / repository.DATABASE_NAME
        )[0]
        with repository._connection(
            self.workspace_path / repository.DATABASE_NAME
        ) as connection:
            event_count = connection.execute(
                "SELECT COUNT(*) FROM annotations WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()[0]
        self.assertEqual(sample["rasa_label"], "Bhayanaka")
        self.assertEqual(sample["annotation_status"], "adjudicated")
        self.assertEqual(event_count, 2)

    def test_training_export_requires_consent_and_final_non_ambiguous_annotation(self):
        ready = self.import_one(color=(10, 20, 30))["imported"][0]["sample_id"]
        internal_only = service.import_images(
            self.workspace_path,
            [("internal.png", self.image_bytes((40, 50, 60)))],
            self.import_metadata(consent_status="approved_internal"),
        )["imported"][0]["sample_id"]
        pending_consent = service.import_images(
            self.workspace_path,
            [("pending.png", self.image_bytes((70, 80, 90)))],
            self.import_metadata(consent_status="approved_internal"),
        )["imported"][0]["sample_id"]
        service.update_consent(
            self.workspace_path,
            pending_consent,
            "pending",
            "consent-ref-pending",
            "ann_13ab82ef",
        )
        ambiguous = service.import_images(
            self.workspace_path,
            [("ambiguous.png", self.image_bytes((100, 110, 120)))],
            self.import_metadata(),
        )["imported"][0]["sample_id"]

        self.annotate(ready)
        self.annotate(internal_only)
        self.annotate(pending_consent)
        self.annotate(ambiguous, ambiguous=True)

        preview = service.export_preview(self.workspace_path)
        self.assertEqual(preview["qa_eligible"], 3)
        self.assertEqual(preview["training_eligible"], 1)

        exported = service.export_dataset(self.workspace_path, "training")
        self.assertTrue(
            (
                Path(exported["dataset_dir"]).parent / "export_manifest.json"
            ).is_file()
        )
        with Path(exported["metadata_file"]).open(
            encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sample_id"], ready)
        self.assertEqual(rows[0]["consent_status"], "approved_internal_and_features")
        self.assertNotIn("consent_record_ref", rows[0])

        exported_image = Path(exported["dataset_dir"]) / rows[0]["source_file"]
        sample = next(
            item
            for item in repository.list_samples(
                self.workspace_path / repository.DATABASE_NAME
            )
            if item["sample_id"] == ready
        )
        original_copy = self.workspace_path / sample["source_file"]
        self.assertEqual(exported_image.read_bytes(), original_copy.read_bytes())
        self.assertEqual(
            hashlib.sha256(exported_image.read_bytes()).hexdigest(), sample["sha256"]
        )
        with zipfile.ZipFile(exported["archive_path"]) as archive:
            self.assertIn("dataset/metadata.csv", archive.namelist())
            self.assertIn(
                f"dataset/{rows[0]['source_file']}",
                archive.namelist(),
            )

    def test_qa_export_includes_internal_consent_but_not_pending_consent(self):
        qa_sample = self.import_one(
            color=(12, 30, 60), consent_status="approved_internal"
        )["imported"][0]["sample_id"]
        pending_sample = self.import_one(
            color=(80, 90, 100), consent_status="approved_internal"
        )["imported"][0]["sample_id"]
        service.update_consent(
            self.workspace_path,
            pending_sample,
            "pending",
            "consent-ref-pending",
            "ann_13ab82ef",
        )

        exported = service.export_dataset(self.workspace_path, "qa")
        with Path(exported["metadata_file"]).open(
            encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sample_id"], qa_sample)
        self.assertEqual(rows[0]["consent_status"], "approved_internal")

    def test_withdrawal_removes_app_copy_and_annotation_content(self):
        sample_id = self.import_one()["imported"][0]["sample_id"]
        self.annotate(sample_id)
        sample = repository.list_samples(
            self.workspace_path / repository.DATABASE_NAME
        )[0]
        original_copy = self.workspace_path / sample["source_file"]
        self.assertTrue(original_copy.is_file())

        service.withdraw_sample(self.workspace_path, sample_id)

        self.assertFalse(original_copy.exists())
        withdrawn = repository.list_samples(
            self.workspace_path / repository.DATABASE_NAME
        )[0]
        self.assertIsNotNone(withdrawn["withdrawn_at"])
        self.assertIsNone(withdrawn["performer_id"])
        self.assertEqual(withdrawn["consent_status"], "withdrawn")
        self.assertIsNone(withdrawn["annotation_status"])
        self.assertEqual(service.export_preview(self.workspace_path)["withdrawn"], 1)

    def test_existing_validator_accepts_export_metadata_and_images(self):
        sample_id = self.import_one()["imported"][0]["sample_id"]
        self.annotate(sample_id)
        exported = service.export_dataset(self.workspace_path, "training")

        result = service.run_validator(
            Path(exported["dataset_dir"]),
            Path(exported["metadata_file"]),
            Path(exported["dataset_dir"]).parent / "validation",
        )

        self.assertEqual(result["sample_count"], 1)
        self.assertEqual(result["required_fields_missing"], [])
        self.assertEqual(result["file_read_status_counts"]["readable"], 1)

    def import_metadata(self, consent_status="approved_internal_and_features"):
        return {
            "performer_id": "p_4f81a2c0",
            "performer_id_verified": True,
            "session_id": "s_28c41fd0",
            "capture_date": "2026-12-12",
            "camera_conditions": {"camera_angle": "eye_level"},
            "consent_status": consent_status,
            "consent_record_ref": "consent-ref-1",
            "consent_recorded_by": "ann_13ab82ef",
        }


if __name__ == "__main__":
    unittest.main()
