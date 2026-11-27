"""Static regression checks for the standalone ShapeQ variant."""

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
ADAPTIVE = SRC / 'shapeq_adaptive'
GENERATOR_SOURCES = [
    SRC / 'shapeq.py',
    SRC / 'shapeq_generator_core.py',
    SRC / 'shapeq_generator_config.py',
    *ADAPTIVE.glob('*.py'),
]


def parsed(path):
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


class StructureTest(unittest.TestCase):
    def test_generator_sources_parse(self):
        for path in GENERATOR_SOURCES:
            with self.subTest(path=path.name):
                parsed(path)

    def test_cam_erasing_requires_opt_in(self):
        tree = parsed(ADAPTIVE / 'cli.py')
        option = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and any(isinstance(arg, ast.Constant)
                    and arg.value == '--use_cam_erasing' for arg in node.args)
        )
        settings = {keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in option.keywords}
        self.assertEqual(settings['action'], 'store_true')
        self.assertFalse(settings.get('default', False))

    def test_private_method_calls_resolve(self):
        defined = set()
        called = set()
        for path in GENERATOR_SOURCES:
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

    def test_step_artifact_constructor_matches_dataclass(self):
        step_output = parsed(ADAPTIVE / 'step_output.py')
        optimization = parsed(ADAPTIVE / 'optimization.py')
        artifact_class = next(
            node for node in step_output.body
            if isinstance(node, ast.ClassDef) and node.name == 'StepArtifacts'
        )
        fields = {
            node.target.id for node in artifact_class.body
            if (isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name))
        }
        constructor = next(
            node for node in ast.walk(optimization)
            if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == 'StepArtifacts')
        )
        keywords = {keyword.arg for keyword in constructor.keywords}
        self.assertEqual(keywords, fields)


if __name__ == '__main__':
    unittest.main()
