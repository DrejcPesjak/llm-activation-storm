from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from activation_storm import running
from activation_storm.activations import Activations
from activation_storm.loaded_model import LoadedModel
from activation_storm.web.routes import ActivationStormApp, build_flow_steps
from activation_storm.web.server import (
    ActivationStormHandler,
    _json_safe,
    static_target,
)
from activation_storm.types import (
    ModelInfo,
    TopToken,
)


FULL_STAGE_SEQUENCE = [
    'embeddings',
    'attn_out',
    'resid_after_attn',
    'mlp_out',
    'resid_after_mlp',
]


class FakeAdapter:
    """Stands in for a model file. Records what each run was asked to capture."""

    def __init__(self, loaded_model, name='tl:fake'):
        self.loaded_model = loaded_model
        self.name = name
        self.in_memory = False
        self.include_attention_calls: list[bool] = []
        self.include_logits_calls: list[bool] = []

    def load(self):
        with self.loaded_model.use(self.name):
            self.in_memory = True

    def release(self):
        self.in_memory = False

    def architecture_text(self) -> str:
        with self.loaded_model.use(self.name):
            return "FakeModel(\n  (layers): FakeStack()\n)"

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            id=self.name,
            label='Fake',
            layer_count=2,
            layer_width=4,
            stage_sequence=FULL_STAGE_SEQUENCE,
            prompt_mode='base',
            default_prompt='The capital of France is',
        )

    def run(
        self,
        prompt: str,
        *,
        include_attention: bool = True,
        include_logits: bool = True,
    ) -> Activations:
        if not prompt.strip():
            raise ValueError('Prompt must not be empty.')
        with self.loaded_model.use(self.name):
            self.in_memory = True
            self.include_attention_calls.append(include_attention)
            self.include_logits_calls.append(include_logits)
            return Activations(
                model=self.model_info(),
                prompt=prompt,
                rendered_prompt=prompt,
                tokens=['hello'],
                token_ids=[42],
                prompt_token_mask=[True],
                positions=[0],
                target_position=0,
                target_token='hello',
                target_token_id=42,
                stages={
                    -1: {'embeddings': torch.tensor([[-1.0, 0.0, 1.0, 0.5]])},
                    0: {
                        'attn_out': torch.ones(1, 4),
                        'resid_after_attn': torch.ones(1, 4) * 2,
                        'mlp_out': torch.ones(1, 4) * 3,
                        'resid_after_mlp': torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                    },
                    1: {
                        'attn_out': torch.ones(1, 4) * 5,
                        'resid_after_attn': torch.ones(1, 4) * 6,
                        'mlp_out': torch.ones(1, 4) * 7,
                        'resid_after_mlp': torch.tensor([[2.0, 4.0, 6.0, 8.0]]),
                    },
                },
                attentions=(
                    {0: torch.ones(1, 1, 1), 1: torch.ones(1, 1, 1)}
                    if include_attention
                    else None
                ),
                layer_logits=(
                    {
                        -1: torch.tensor([0.0, 1.0, 2.0]),
                        0: torch.tensor([0.5, 1.5, 2.5]),
                        1: torch.tensor([1.0, 2.0, 3.0]),
                    }
                    if include_logits
                    else None
                ),
                layer_top_tokens=(
                    {
                        0: [TopToken(token_id=1, token='world', logit=3.5)],
                        1: [TopToken(token_id=2, token='again', logit=2.5)],
                    }
                    if include_logits
                    else None
                ),
            )


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.static_dir = Path(self.tempdir.name) / 'static'
        self.static_dir.mkdir()
        static_dir = self.static_dir
        (static_dir / 'index.html').write_text('<h1>ok</h1>', encoding='utf-8')
        self.original_models = running._MODELS
        self.original_loaded = running._LOADED_MODEL
        self.loaded_model = LoadedModel()
        self.fake_adapter = FakeAdapter(self.loaded_model)
        self.loaded_model.register('tl:fake', self.fake_adapter.release)
        running._MODELS = {'tl:fake': self.fake_adapter}
        running._LOADED_MODEL = self.loaded_model
        self.log_dir = Path(self.tempdir.name) / 'logs'
        self.app = ActivationStormApp(static_dir=static_dir, log_dir=self.log_dir)

    def tearDown(self):
        running._MODELS = self.original_models
        running._LOADED_MODEL = self.original_loaded
        self.tempdir.cleanup()

    def test_models_payload(self):
        payload = self.app.models_payload()
        self.assertIsNone(payload['loaded'])
        self.assertFalse(payload['logging_enabled'])
        self.assertEqual(payload['models'][0]['stage_sequence'][0], 'embeddings')
        self.assertEqual(payload['skipped'], [])

    def test_a_model_file_that_could_not_be_used_reaches_the_page(self):
        """Printing it to the terminal is not enough -- nobody is watching it."""
        from activation_storm import running

        with mock.patch.object(
            running, 'skipped_models', return_value=[('custom_broken', 'RuntimeError: boom')]
        ):
            payload = self.app.models_payload()

        self.assertEqual(
            payload['skipped'], [{'name': 'custom_broken', 'error': 'RuntimeError: boom'}]
        )

    def test_load_and_unload_are_explicit(self):
        payload = self.app.load_model_payload({'name': 'tl:fake'})
        self.assertEqual(payload['status'], 'ready')
        self.assertEqual(self.app.models_payload()['loaded'], 'tl:fake')
        self.assertTrue(self.fake_adapter.in_memory)

        payload = self.app.unload_model_payload()
        self.assertEqual(payload, {'status': 'empty'})
        self.assertIsNone(self.app.models_payload()['loaded'])
        self.assertFalse(self.fake_adapter.in_memory)

    def test_load_validates_the_name(self):
        with self.assertRaises(ValueError):
            self.app.load_model_payload({'name': 'missing'})

    def test_analyze_requires_a_loaded_model(self):
        with self.assertRaises(ValueError):
            self.app.analyze({'prompt': 'hello'})

    def test_analyze_returns_serializable_payload(self):
        self.app.load_model_payload({'name': 'tl:fake'})
        payload = self.app.analyze({'prompt': 'hello'})
        self.assertEqual(payload['tokens'], ['hello'])
        self.assertEqual(payload['prompt_token_mask'], [True])
        self.assertEqual(payload['steps'][0]['stage'], 'embeddings')
        self.assertEqual(payload['steps'][1]['stage'], 'attn_out')
        self.assertEqual(payload['steps'][0]['rows'], 1)
        self.assertEqual(payload['target_position'], 0)
        self.assertEqual(payload['target_token'], 'hello')
        self.assertEqual(payload['layers'][0]['top_tokens'][0]['token'], 'world')
        self.assertEqual(payload['layers'][1]['layer'], 1)
        self.assertIn('kurtosis', payload['layers'][0]['metrics'])
        self.assertEqual(self.fake_adapter.include_attention_calls[-1], True)
        self.assertEqual(self.fake_adapter.include_logits_calls[-1], True)
        self.assertEqual(list((Path(self.tempdir.name) / 'logs').glob('*')), [])

    def test_one_analyze_is_one_forward_pass(self):
        self.app.load_model_payload({'name': 'tl:fake'})
        self.app.analyze({'prompt': 'hello'})

        self.assertEqual(len(self.fake_adapter.include_attention_calls), 1)
        self.assertEqual(len(self.fake_adapter.include_logits_calls), 1)

    def test_analyze_holds_the_model_slot_until_the_tensors_are_released(self):
        self.app.load_model_payload({'name': 'tl:fake'})
        builder_entered = threading.Event()
        allow_builder_to_finish = threading.Event()
        unload_finished = threading.Event()
        errors = []

        def blocking_builder(activations):
            builder_entered.set()
            if not allow_builder_to_finish.wait(timeout=2):
                raise AssertionError("test did not release the picture builder")
            return build_flow_steps(activations)

        def analyze():
            try:
                self.app.analyze({'prompt': 'hello'})
            except Exception as exc:
                errors.append(exc)

        def unload():
            self.app.unload_model_payload()
            unload_finished.set()

        with mock.patch(
            'activation_storm.web.routes.build_flow_steps',
            side_effect=blocking_builder,
        ):
            analysis_thread = threading.Thread(target=analyze)
            analysis_thread.start()
            self.assertTrue(builder_entered.wait(timeout=2))

            unload_thread = threading.Thread(target=unload)
            unload_thread.start()
            self.assertFalse(
                unload_finished.wait(timeout=0.1),
                "unload entered while the first request still held activations",
            )
            allow_builder_to_finish.set()
            analysis_thread.join(timeout=2)
            unload_thread.join(timeout=2)

        self.assertEqual(errors, [])
        self.assertTrue(unload_finished.is_set())
        self.assertFalse(analysis_thread.is_alive())
        self.assertFalse(unload_thread.is_alive())

    def test_metric_catalog_matches_the_registry_display_hints(self):
        from activation_storm.metrics import list_metrics

        self.app.load_model_payload({'name': 'tl:fake'})
        payload = self.app.analyze({'prompt': 'hello'})
        catalog_metrics = [
            metric
            for group in payload['metric_catalog']
            for metric in group['metrics']
        ]

        self.assertEqual(
            [metric['name'] for metric in catalog_metrics],
            [info.name for info in list_metrics()],
        )
        top_energy = next(
            metric for metric in catalog_metrics if metric['name'] == 'top_energy_share'
        )
        self.assertEqual(top_energy['unit'], 'percent')
        self.assertEqual(top_energy['decimals'], 1)
        self.assertTrue(top_energy['description'])

    def test_a_metric_registered_at_startup_appears_in_the_response_catalog(self):
        from activation_storm.metrics.registry import _REGISTRY, metric

        try:
            @metric(
                name='browser_metric',
                group='activation',
                label='Browser Metric',
                needs='residual',
                unit='percent',
                decimals=3,
                description='Registered only for this test.',
            )
            def browser_metric(residual):
                return 0.5

            self.app.load_model_payload({'name': 'tl:fake'})
            payload = self.app.analyze({'prompt': 'hello'})
            item = next(
                item
                for group in payload['metric_catalog']
                for item in group['metrics']
                if item['name'] == 'browser_metric'
            )
            self.assertEqual((item['unit'], item['decimals']), ('percent', 3))
        finally:
            _REGISTRY.pop('browser_metric', None)

    def test_analyze_saves_the_run_when_logging_is_enabled(self):
        app = ActivationStormApp(static_dir=self.static_dir, save_runs=True, log_dir=self.log_dir)

        app.load_model_payload({'name': 'tl:fake'})
        payload = app.analyze({'prompt': 'hello', 'save': True})

        self.assertEqual(payload['target_token'], 'hello')
        self.assertTrue(payload['saved_to'].endswith('.jsonl'))
        files = list(self.log_dir.glob('metrics_*.jsonl'))
        self.assertEqual(len(files), 1)
        lines = files[0].read_text(encoding='utf-8').strip().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record['format_version'], 2)
        self.assertEqual(record['source'], 'gui')
        self.assertIsNone(record['batch_id'])
        self.assertEqual(record['model']['name'], 'tl:fake')
        self.assertEqual(record['prompt']['text'], 'hello')
        self.assertEqual(record['prompt']['tokens'], ['hello'])
        self.assertEqual(record['layers'][0]['layer'], 0)
        self.assertIn('kurtosis', record['layers'][0]['metrics'])

    def test_unticked_save_writes_nothing_even_when_logging_is_allowed(self):
        app = ActivationStormApp(
            static_dir=self.static_dir,
            save_runs=True,
            log_dir=self.log_dir,
        )
        app.load_model_payload({'name': 'tl:fake'})

        payload = app.analyze({'prompt': 'hello', 'save': False})

        self.assertIsNone(payload['saved_to'])
        self.assertEqual(list(self.log_dir.glob('*.jsonl')), [])

    def test_disable_logging_is_a_hard_permission(self):
        self.app.load_model_payload({'name': 'tl:fake'})

        payload = self.app.analyze(
            {'prompt': 'hello', 'save': True, 'save_activations': True}
        )

        self.assertIsNone(payload['saved_to'])
        self.assertFalse(self.log_dir.exists())

    def test_raw_activations_are_written_only_when_asked_for(self):
        app = ActivationStormApp(
            static_dir=self.static_dir,
            save_runs=True,
            log_dir=self.log_dir,
        )
        app.load_model_payload({'name': 'tl:fake'})

        app.analyze({'prompt': 'numbers only', 'save': True})
        self.assertFalse((self.log_dir / 'activations').exists())

        app.analyze(
            {
                'prompt': 'with tensors',
                'save': True,
                'save_activations': True,
            }
        )
        activation_files = list((self.log_dir / 'activations').glob('*.npz'))
        self.assertEqual(len(activation_files), 1)
        log_file = next(self.log_dir.glob('metrics_*.jsonl'))
        records = [
            json.loads(line)
            for line in log_file.read_text(encoding='utf-8').splitlines()
        ]
        self.assertIsNone(records[0]['activations_file'])
        self.assertTrue(records[1]['activations_file'].endswith('.npz'))

    def test_saving_failure_does_not_break_analysis(self):
        """A log the app cannot write must not take the answer away."""
        app = ActivationStormApp(
            static_dir=self.static_dir,
            save_runs=True,
            # a file where the folder should be, so writing cannot work
            log_dir=self.static_dir / 'index.html',
        )

        app.load_model_payload({'name': 'tl:fake'})
        payload = app.analyze({'prompt': 'hello', 'save': True})

        self.assertEqual(payload['target_token'], 'hello')

    def test_architecture_payload_returns_model_printout(self):
        self.app.load_model_payload({'name': 'tl:fake'})
        payload = self.app.architecture_payload()
        self.assertEqual(payload['model']['id'], 'tl:fake')
        self.assertIn('FakeModel', payload['architecture'])

    def test_architecture_requires_a_loaded_model(self):
        with self.assertRaises(ValueError):
            self.app.architecture_payload()

    def test_runs_payload_reads_logged_metrics(self):
        app = ActivationStormApp(static_dir=self.static_dir, save_runs=True, log_dir=self.log_dir)
        app.load_model_payload({'name': 'tl:fake'})
        app.analyze({'prompt': 'hello', 'save': True})

        payload = app.runs_payload()

        self.assertEqual(payload['dir'], str(self.log_dir))
        self.assertEqual(len(payload['runs']), 1)
        self.assertEqual(payload['runs'][0]['model_id'], 'tl:fake')
        self.assertEqual(payload['runs'][0]['prompt_preview'], 'hello')
        self.assertEqual(payload['runs'][0]['source'], 'gui')
        self.assertIsNone(payload['runs'][0]['batch_id'])

    def test_compare_payload_averages_selection(self):
        app = ActivationStormApp(static_dir=self.static_dir, save_runs=True, log_dir=self.log_dir)
        app.load_model_payload({'name': 'tl:fake'})
        app.analyze({'prompt': 'hello', 'save': True})
        app.analyze({'prompt': 'world', 'save': True})

        # Runs now carry a generated id, so ask the page which runs it can see
        # rather than guessing a file name and line number.
        run_ids = [run['run_id'] for run in app.runs_payload()['runs']]
        self.assertEqual(len(run_ids), 2)

        result = app.compare_payload({
            'mode': 'average',
            'run_ids': run_ids,
        })

        self.assertEqual(result['group_a']['run_count'], 2)
        self.assertIn('layer_variance', result['group_a']['metric_trends'])
        self.assertIn('metric_catalog', result)

    def handler(self, path, payload=None):
        handler = ActivationStormHandler.__new__(ActivationStormHandler)
        handler.server = SimpleNamespace(app=self.app)
        handler.path = path
        encoded = json.dumps(payload or {}).encode('utf-8')
        handler.headers = {'Content-Length': str(len(encoded))}
        handler.rfile = io.BytesIO(encoded)
        handler._send_json = mock.Mock()
        handler._redirect = mock.Mock()
        return handler

    def test_http_analyze_and_architecture_return_400_without_a_model(self):
        analyze = self.handler('/api/analyze', {'prompt': 'hello'})
        analyze.do_POST()
        self.assertEqual(analyze._send_json.call_args.args[0], HTTPStatus.BAD_REQUEST)

        architecture = self.handler('/api/architecture')
        architecture.do_GET()
        self.assertEqual(
            architecture._send_json.call_args.args[0],
            HTTPStatus.BAD_REQUEST,
        )

    def test_http_load_and_unload_routes_dispatch(self):
        load = self.handler('/api/model/load', {'name': 'tl:fake'})
        load.do_POST()
        status, payload = load._send_json.call_args.args
        self.assertEqual(status, HTTPStatus.OK)
        self.assertEqual(payload['status'], 'ready')
        self.assertEqual(self.app.models_payload()['loaded'], 'tl:fake')

        unload = self.handler('/api/model/unload')
        unload.do_POST()
        status, payload = unload._send_json.call_args.args
        self.assertEqual((status, payload), (HTTPStatus.OK, {'status': 'empty'}))
        self.assertIsNone(self.app.models_payload()['loaded'])

    def test_removed_layer_analysis_route_returns_404(self):
        handler = self.handler('/api/layer-analysis', {'prompt': 'hello'})
        handler.do_POST()

        self.assertEqual(
            handler._send_json.call_args.args,
            (HTTPStatus.NOT_FOUND, {'error': 'Not found'}),
        )

    def test_compare_routes_dispatch_and_old_page_redirects(self):
        runs = self.handler(f'/api/runs?dir={self.log_dir}')
        runs.do_GET()
        status, payload = runs._send_json.call_args.args
        self.assertEqual(status, HTTPStatus.OK)
        self.assertEqual(payload['dir'], str(self.log_dir))

        compare = self.handler('/api/compare', {'mode': 'average', 'run_ids': []})
        compare.do_POST()
        self.assertEqual(
            compare._send_json.call_args.args[0],
            HTTPStatus.BAD_REQUEST,
        )

        redirect = self.handler('/cross-inspect')
        redirect.do_GET()
        redirect._redirect.assert_called_once_with('/compare')


class PictureBuilderTests(unittest.TestCase):
    def activations(self, stage_sequence):
        stages = {
            -1: {'embeddings': torch.tensor([[-1.0, 0.0, 1.0]])},
            0: {
                'attn_out': torch.ones(1, 3),
                'resid_after_attn': torch.ones(1, 3) * 2,
                'mlp_out': torch.ones(1, 3) * 3,
                'resid_after_mlp': torch.ones(1, 3) * 4,
            },
            1: {
                'attn_out': torch.ones(1, 3) * 5,
                'resid_after_attn': torch.ones(1, 3) * 6,
                'mlp_out': torch.ones(1, 3) * 7,
                'resid_after_mlp': torch.ones(1, 3) * 8,
            },
        }
        return Activations(
            model=ModelInfo(
                id='tl:fake',
                label='Fake',
                layer_count=2,
                layer_width=3,
                stage_sequence=stage_sequence,
            ),
            prompt='hello',
            rendered_prompt='hello',
            tokens=['hello'],
            token_ids=[1],
            prompt_token_mask=[True],
            positions=[0],
            target_position=0,
            target_token='hello',
            target_token_id=1,
            stages=stages,
        )

    def test_full_sequence_keeps_stage_order_labels_and_picture_bytes(self):
        steps = build_flow_steps(self.activations(FULL_STAGE_SEQUENCE))

        self.assertEqual(
            [step.stage for step in steps],
            ['embeddings', *FULL_STAGE_SEQUENCE[1:], *FULL_STAGE_SEQUENCE[1:]],
        )
        self.assertEqual(
            [step.stage_label for step in steps[:5]],
            ['EMB', 'ATTN', 'RESID', 'MLP', 'RESID'],
        )
        self.assertEqual([step.step_index for step in steps], list(range(9)))
        self.assertEqual((steps[0].layer, steps[1].layer), (-1, 0))
        self.assertEqual((steps[0].rows, steps[0].cols), (1, 3))
        self.assertEqual(list(base64.b64decode(steps[0].pixels)), [0, 128, 255])

    def test_pythia_sequence_has_four_steps_per_layer_without_a_fake_stage(self):
        sequence = ['embeddings', 'attn_out', 'mlp_out', 'resid_after_mlp']
        steps = build_flow_steps(self.activations(sequence))

        self.assertEqual(len(steps), 1 + (2 * 3))
        self.assertNotIn('resid_after_attn', [step.stage for step in steps])
        self.assertEqual(
            [step.stage for step in steps[1:4]],
            ['attn_out', 'mlp_out', 'resid_after_mlp'],
        )


class ServerSafetyTests(unittest.TestCase):
    def test_unavailable_metrics_become_standard_json_nulls(self):
        payload = {
            'layers': [
                {'metrics': {'missing': float('nan'), 'overflow': float('inf')}}
            ],
        }

        safe = _json_safe(payload)
        encoded = json.dumps(safe, allow_nan=False)

        self.assertEqual(
            json.loads(encoded)['layers'][0]['metrics'],
            {'missing': None, 'overflow': None},
        )

    def test_static_paths_cannot_escape_to_a_sibling_with_the_same_prefix(self):
        with tempfile.TemporaryDirectory() as tempdir:
            parent = Path(tempdir)
            pages = parent / 'pages'
            sibling = parent / 'pages_backup'
            pages.mkdir()
            sibling.mkdir()
            (pages / 'index.html').write_text('home', encoding='utf-8')
            (sibling / 'secret.txt').write_text('secret', encoding='utf-8')

            self.assertEqual(static_target(pages, '/'), pages / 'index.html')
            self.assertIsNone(
                static_target(pages, '/../pages_backup/secret.txt')
            )

    def test_all_browser_assets_exist_and_are_declared_as_package_data(self):
        root = Path(__file__).parents[1]
        pages = root / 'src' / 'activation_storm' / 'web' / 'pages'
        expected = {
            'app.js',
            'compare.html',
            'compare.js',
            'index.html',
            'styles.css',
        }
        self.assertEqual({path.name for path in pages.iterdir()}, expected)
        project_config = (root / 'pyproject.toml').read_text(encoding='utf-8')
        self.assertIn(
            'activation_storm = ["web/pages/*"]',
            project_config,
        )

    def test_non_loopback_binding_prints_a_warning(self):
        from activation_storm.web import server

        fake_server = mock.Mock()
        fake_server.serve_forever.side_effect = KeyboardInterrupt
        output = io.StringIO()
        with mock.patch.object(
            server, 'ActivationStormServer', return_value=fake_server
        ), redirect_stdout(output):
            server.run_server(host='192.0.2.1', port=8123)

        self.assertIn('WARNING', output.getvalue())
        self.assertIn('non-loopback', output.getvalue())
        fake_server.server_close.assert_called_once()

    def test_loopback_addresses_are_recognized(self):
        from activation_storm.web.server import _is_loopback

        self.assertTrue(_is_loopback('127.0.0.1'))
        self.assertTrue(_is_loopback('::1'))
        self.assertTrue(_is_loopback('localhost'))
        self.assertFalse(_is_loopback('0.0.0.0'))


if __name__ == '__main__':
    unittest.main()
