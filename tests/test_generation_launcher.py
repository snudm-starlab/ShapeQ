"""Regression checks for preset selection and matched launcher runs."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import unittest


BASH = shutil.which('bash')
SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'src/scripts/adaptive_erase'
LAUNCHER = SCRIPT_DIR / 'run_adaptive_gen.sh'
RESNET18_MIX = SCRIPT_DIR / 'run_imagenet_resnet18_crop_preset_mix.sh'
RESNET50_MIX = SCRIPT_DIR / 'run_imagenet_resnet50_preset_mix.sh'


@unittest.skipUnless(BASH, 'Bash is required for launcher tests')
class GenerationLauncherTest(unittest.TestCase):
    def preview(self, launcher=LAUNCHER, **settings):
        env = {
            'PATH': os.environ.get('PATH', os.defpath),
            'DRY_RUN': '1',
            'PYTHON_BIN': 'preview-only',
            **settings,
        }
        return subprocess.run([BASH, str(launcher)], env=env, text=True,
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

    def mix_commands(self, launcher, **settings):
        result = self.preview(launcher, **settings)
        self.assertEqual(result.returncode, 0, result.stderr)
        return [shlex.split(line) for line in result.stdout.splitlines()
                if line.startswith('CUDA_VISIBLE_DEVICES=')]

    def test_resnet18_mix_passes_crop_settings_and_preserves_selection_order(self):
        commands = self.mix_commands(
            RESNET18_MIX, PRESETS='6,2', GEN_SEED='17',
            GEN_BATCH='4', IMAGES_PER_PRESET='8', OUT_ROOT='outputs/matched runs',
            L_CROP_CONSISTENCY='0.07')
        self.assertEqual(len(commands), 2)
        for preset, command in zip((6, 2), commands):
            with self.subTest(preset=preset):
                for option, expected in (
                    ('--model_name', 'resnet18'), ('--lambda_crop_consistency', '0.07'),
                    ('--batch_size', '4'), ('--total_images', '8'), ('--seed', '17'),
                    ('--output_dir', f'outputs/matched runs/preset{preset}_seed17'),
                ):
                    self.assertEqual(command[command.index(option) + 1], expected)
                self.assertIn('--balanced_labels', command)
                self.assertEqual('--cam_phase_auto_stop' in command, preset == 6)

    def test_resnet50_mix_keeps_its_own_schedule_and_objectives(self):
        commands = self.mix_commands(
            RESNET50_MIX, PRESETS='2,5,6', L_CROP_CONSISTENCY='0.9',
            STRUCTURAL_PRESET='1', STAGES_ITERS='1,1,1', PRESET2_PATCH='28')
        self.assertEqual(len(commands), 3)
        for command, mode in zip(commands, ('cam_relative_margin', 'composition_margin', 'legacy')):
            with self.subTest(mode=mode):
                for option, expected in (
                    ('--model_name', 'resnet50'), ('--lambda_crop_consistency', '0'),
                    ('--iters_per_stage', '2500,2500,3500'), ('--shape_loss_mode', mode),
                ):
                    self.assertEqual(command[command.index(option) + 1], expected)
                self.assertEqual('--use_cam_erasing' in command, mode == 'cam_relative_margin')
                self.assertEqual('--use_stage3_residual_metrics' in command, mode == 'legacy')
        self.assertEqual(commands[0][commands[0].index('--patch_size') + 1], '56')

    def test_invalid_mix_list_fails_before_any_command(self):
        for launcher in (RESNET18_MIX, RESNET50_MIX):
            for presets in ('1,3', '1,', '1,,2', '2,6,2'):
                with self.subTest(launcher=launcher.name, presets=presets):
                    result = self.preview(launcher, PRESETS=presets)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, '')
                    self.assertIn('PRESETS', result.stderr)
