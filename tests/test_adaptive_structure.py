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
        self.assertEqual(widths, [90, 90])


if __name__ == '__main__':
    unittest.main()
