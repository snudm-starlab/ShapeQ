"""Regression checks for preset selection and matched launcher runs."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest


BASH = shutil.which('bash')
LAUNCHER = (Path(__file__).resolve().parents[1]
            / 'src/scripts/adaptive_erase/run_adaptive_gen.sh')


@unittest.skipUnless(BASH, 'Bash is required for launcher tests')
class GenerationLauncherTest(unittest.TestCase):
    def preview(self, **settings):
        env = {
            'PATH': os.environ.get('PATH', os.defpath),
            'DRY_RUN': '1',
            'PYTHON_BIN': 'preview-only',
            **settings,
        }
        return subprocess.run([BASH, str(LAUNCHER)], env=env, text=True,
                              capture_output=True)

    def command(self, **settings):
        result = self.preview(**settings)
        self.assertEqual(result.returncode, 0, result.stderr)
        return shlex.split(result.stdout)

    def test_recipe_selects_the_intended_objectives(self):
        recipes = (
            ('0', 'legacy', False, False),
            ('1', 'target_margin', True, True),
            ('2', 'cam_relative_margin', True, True),
            ('4', 'multiscale_lowpass_margin', True, True),
            ('5', 'composition_margin', True, False),
            ('6', 'legacy', False, False),
        )
        for preset, mode, shape, erasing in recipes:
            with self.subTest(preset=preset):
                command = self.command(STRUCTURAL_PRESET=preset)
                self.assertEqual(command[command.index('--shape_loss_mode') + 1], mode)
                self.assertEqual('--use_shape_shuffle' in command, shape)
                self.assertEqual('--use_cam_erasing' in command, erasing)
                self.assertEqual('--save_erased_cam' in command, erasing)

    def test_dataset_defaults_and_preset_overrides(self):
        for dataset, patch, sizes, grid in (
            ('imagenet', '56', '28,40,56', '6'),
            ('cifar10', '8', '8,12,16', '4'),
            ('cifar100', '8', '8,12,16', '4'),
        ):
            with self.subTest(dataset=dataset):
                cases = (
                    ('2', '--patch_size', patch, 'PRESET2_PATCH', '16'),
                    ('4', '--shape_lowpass_sizes', sizes, 'PRESET4_LOWPASS_SIZES', '6,10,14'),
                    ('5', '--shape_grid_size', grid, 'PRESET5_GRID_SIZE', '5'),
                )
                for preset, option, expected, override, custom in cases:
                    command = self.command(DATASET=dataset, STRUCTURAL_PRESET=preset)
                    self.assertEqual(command[command.index(option) + 1], expected)
                    command = self.command(DATASET=dataset, STRUCTURAL_PRESET=preset,
                                           **{override: custom})
                    self.assertEqual(command[command.index(option) + 1], custom)

    def test_no_shape_control_keeps_all_other_matched_settings(self):
        for preset in ('1', '2', '4', '5'):
            with self.subTest(preset=preset):
                settings = dict(STRUCTURAL_PRESET=preset, SHARD_ID='1', NUM_SHARDS='2')
                recipe = self.command(**settings)
                control = self.command(**settings, NO_SHAPE_CONTROL='1')
                output_arg = recipe.index('--output_dir') + 1
                self.assertTrue(recipe[output_arg].endswith(f'_preset{preset}_shard1of2'))
                recipe[output_arg] = recipe[output_arg].replace('_shard', '_noshape_shard')
                recipe[recipe.index('--lambda_shape') + 1] = '0'
                recipe.remove('--use_shape_shuffle')
                self.assertEqual(control, recipe)

    def test_cam_phases_enable_both_diagnostics(self):
        command = self.command(STRUCTURAL_PRESET='6')
        self.assertIn('--cam_phase_auto_stop', command)
        self.assertIn('--use_stage3_peak_metrics', command)
        self.assertIn('--use_stage3_residual_metrics', command)
        self.assertNotIn('--use_cam_anchor_grid', command)

    def test_unsupported_preset_fails_before_printing_a_command(self):
        result = self.preview(STRUCTURAL_PRESET='3')
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, '')
        self.assertIn('STRUCTURAL_PRESET', result.stderr)
