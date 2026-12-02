"""Regression checks for balanced selection and reproducible output."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.scripts.adaptive_erase import select_crop_erase_preset_mix as mix


class CropErasePresetMixTest(unittest.TestCase):
    def test_selection_is_seeded_and_balanced(self):
        pools = {
            (source, preset): {
                class_id: [Path(source, str(preset), f'synthetic_class{class_id:04d}_img000000.png')]
                for class_id in range(1000)
            }
            for source in mix.SOURCES for preset in mix.PRESETS
        }
        selected = mix.assign_output_names(mix.select_samples(pools, 42))
        self.assertEqual(selected, mix.assign_output_names(mix.select_samples(pools, 42)))
        self.assertNotEqual(selected, mix.assign_output_names(mix.select_samples(pools, 43)))
        self.assertEqual(len({sample.output_name for sample in selected}), 5120)
        self.assertEqual(len({sample.source_path for sample in selected}), 5120)
        for preset in mix.PRESETS:
            samples = [sample for sample in selected if sample.preset == preset]
            self.assertEqual(Counter(sample.source for sample in samples),
                             {'crop': 768, 'erase': 256})
            self.assertEqual({sample.class_id for sample in samples}, set(range(1000)))
        summary = mix.validate_selection(selected)
        self.assertEqual(summary['class_count_histogram'], {'5': 880, '6': 120})
        self.assertEqual(summary['base_erase_class_histogram'], {'1': 750, '2': 250})
        self.assertEqual(summary['extra_class_count'], 120)

    def test_run_root_uses_final_and_keeps_the_link_filename(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / 'run'
            final = run / 'final'
            final.mkdir(parents=True)
            original = root / 'original.png'
            original.touch()
            (run / 'synthetic_class0999_img000000.png').touch()
            sample = final / 'synthetic_class0123_img000000.png'
            sample.symlink_to(original)
            settings = SimpleNamespace(**{
                f'{source}_preset{preset}_dir': run if source == 'crop' else final
                for source in mix.SOURCES for preset in mix.PRESETS
            })
            paths = mix.input_directories(settings)
            self.assertEqual(set(paths.values()), {final})
            self.assertEqual(mix.scan_directory(paths[('crop', 1)]), {123: [sample]})
            named, = mix.assign_output_names([
                mix.SelectedSample('crop', 1, 123, str(sample), 'base'),
            ])
            self.assertTrue(named.output_name.endswith(sample.name))

    def test_symlink_and_hardlink_aliases_cannot_enter_as_distinct_images(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            directories = {(source, preset): root / f'{source}{preset}'
                           for source in mix.SOURCES for preset in mix.PRESETS}
            for path in directories.values():
                path.mkdir()
            original = root / 'original.png'
            original.touch()
            name = 'synthetic_class0123_img000000.png'
            (directories[('crop', 1)] / name).symlink_to(original)
            os.link(original, directories[('erase', 1)] / name)
            pools = {key: mix.scan_directory(path) for key, path in directories.items()}
            with redirect_stdout(StringIO()):
                with self.assertRaisesRegex(ValueError, 'same image file was supplied'):
                    mix.validate_inputs(directories, pools)

    def test_materialization_failure_cleans_up_before_a_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'original.png'
            original.write_bytes(b'original')
            output = root / 'mix'
            name = 'synthetic_class0123_img000000.png'
            sample = mix.SelectedSample('crop', 1, 123, str(original), 'base', name)

            def copy_then_fail(source, destination, mode):
                destination.write_bytes(b'partial copy')
                raise OSError('copy interrupted')

            with patch.object(mix, 'materialize_file', side_effect=copy_then_fail):
                with self.assertRaisesRegex(OSError, 'copy interrupted'):
                    mix.write_output(output, [sample], {}, {}, 42, 'copy')
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob('.mix.tmp.*')), [])

            mix.write_output(output, [sample], {}, {}, 42, 'copy')
            self.assertEqual((output / 'images' / name).read_bytes(), b'original')
            self.assertTrue((output / 'manifest.csv').is_file())
            self.assertTrue((output / 'summary.json').is_file())
            with self.assertRaises(FileExistsError):
                mix.write_output(output, [sample], {}, {}, 42, 'copy')
