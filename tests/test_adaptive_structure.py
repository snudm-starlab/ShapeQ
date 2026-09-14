"""Static regression checks for the adaptive generator module layout."""

import ast
from collections import Counter
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
ADAPTIVE = SRC / 'shapeq_adaptive'


def parsed(path):
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


class AdaptiveStructureTest(unittest.TestCase):
    def test_sources_parse(self):
        paths = [
            SRC / 'shapeq_adaptive_erase.py',
            SRC / 'shapeq_generator_core.py',
            SRC / 'shapeq_generator_config.py',
            *ADAPTIVE.glob('*.py'),
        ]
        for path in paths:
            with self.subTest(path=path.name):
                parsed(path)

    def test_mixin_methods_are_not_duplicated(self):
        names = []
        for path in ADAPTIVE.glob('*.py'):
            tree = parsed(path)
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name.endswith('Mixin'):
                    names.extend(
                        child.name for child in node.body
                        if isinstance(child, ast.FunctionDef)
                    )
        duplicates = {
            name: count for name, count in Counter(names).items()
            if count > 1
        }
        self.assertEqual(duplicates, {})

    def test_private_method_calls_resolve(self):
        paths = [
            SRC / 'shapeq_generator_core.py',
            SRC / 'shapeq_adaptive_erase.py',
            *ADAPTIVE.glob('*.py'),
        ]
        defined = set()
        called = set()
        for path in paths:
            tree = parsed(path)
            defined.update(
                node.name for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
            called.update(
                node.func.attr for node in ast.walk(tree)
                if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == 'self'
                    and node.func.attr.startswith('_'))
            )
        self.assertEqual(sorted(called - defined), [])

    def test_run_script_flags_are_defined(self):
        parser_flags = set()
        for path in (ADAPTIVE / 'cli.py', SRC / 'shapeq_generator_config.py'):
            for node in ast.walk(parsed(path)):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == 'add_argument'
                        and node.args
                        and isinstance(node.args[0], ast.Constant)):
                    parser_flags.add(node.args[0].value)

        script = (SRC / 'scripts' / 'adaptive_erase'
                  / 'run_adaptive_gen.sh').read_text(encoding='utf-8')
        script_flags = set(re.findall(
            r'--[A-Za-z_][A-Za-z0-9_]*', script))
        self.assertEqual(sorted(script_flags - parser_flags), [])

    def test_run_script_has_imagenet_and_cifar100_profiles(self):
        script = (SRC / 'scripts' / 'adaptive_erase'
                  / 'run_adaptive_gen.sh').read_text(encoding='utf-8')
        self.assertIn('PROFILE_STAGES_RES="84,140,224"', script)
        self.assertIn('PROFILE_STAGES_RES="12,20,32"', script)
        self.assertIn('PROFILE_MODEL="resnet34_cifar100"', script)
        self.assertIn('--teacher_checkpoint', script)

    def test_resnet34_loader_supports_checkpoint_naming_layouts(self):
        source = (SRC / 'utils' / 'get_resnet34.py').read_text(
            encoding='utf-8')
        self.assertIn("'conv1.weight'", source)
        self.assertIn("'layer1.0.conv1.weight'", source)
        self.assertIn("'linear.weight'", source)
        self.assertIn("'features.init_block.conv.weight'", source)
        self.assertIn("'output.weight'", source)

    def test_cam_setup_supports_pytorchcv_and_named_resnet_layouts(self):
        source = (ADAPTIVE / 'cam_control.py').read_text(encoding='utf-8')
        self.assertIn("('features.stage4', 'features.stage3')", source)
        self.assertIn("('layer4', 'layer3')", source)

    def test_crop_consistency_is_opt_in_and_resnet18_only(self):
        cli = (ADAPTIVE / 'cli.py').read_text(encoding='utf-8')
        common = (SRC / 'scripts' / 'adaptive_erase'
                  / 'run_adaptive_gen.sh').read_text(encoding='utf-8')
        resnet18 = (SRC / 'scripts' / 'adaptive_erase'
                    / 'run_imagenet_resnet18_crop_preset_mix.sh').read_text(
                        encoding='utf-8')
        resnet50 = (SRC / 'scripts' / 'adaptive_erase'
                    / 'run_imagenet_resnet50_preset_mix.sh').read_text(
                        encoding='utf-8')

        self.assertIn("default=0.0", cli)
        self.assertIn("args.model_name == 'resnet18'", cli)
        self.assertIn('L_CROP_CONSISTENCY="${L_CROP_CONSISTENCY:-0}"', common)
        self.assertIn('MODEL=resnet18', resnet18)
        self.assertIn('L_CROP_CONSISTENCY="${L_CROP_CONSISTENCY:-0.05}"',
                      resnet18)
        self.assertIn('MODEL=resnet50', resnet50)
        self.assertIn('L_CROP_CONSISTENCY=0', resnet50)

    def test_resnet50_recipe_freezes_the_known_preset_mix(self):
        script = (SRC / 'scripts' / 'adaptive_erase'
                  / 'run_imagenet_resnet50_preset_mix.sh').read_text(
                      encoding='utf-8')
        self.assertIn('PRESETS:-1,2,4,5,6', script)
        self.assertIn('IMAGES_PER_PRESET:-1024', script)
        self.assertIn('STRUCTURAL_PRESET=0', script)
        for mode in ('target_margin', 'cam_relative_margin',
                     'multiscale_lowpass_margin', 'composition_margin'):
            self.assertIn(f'SHAPE_LOSS_MODE={mode}', script)
        self.assertIn('CAM_PHASE_AUTO_STOP=1', script)

    def test_aggregate_history_header_matches_rows(self):
        tree = parsed(ADAPTIVE / 'history.py')
        save_method = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == '_save_loss_history'
        )
        writes = [
            node for node in ast.walk(save_method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'write'
        ]

        widths = []
        for call in writes[:2]:
            value = call.args[0]
            pieces = value.values if isinstance(value, ast.JoinedStr) else [value]
            widths.append(1 + sum(
                piece.value.count('\t')
                for piece in pieces
                if isinstance(piece, ast.Constant)
                and isinstance(piece.value, str)
            ))
        self.assertEqual(widths, [95, 95])


if __name__ == '__main__':
    unittest.main()
