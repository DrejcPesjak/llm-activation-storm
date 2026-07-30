from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path

import torch

from activation_storm.activations import Activations
from activation_storm.api import ActivationStormApp, build_flow_steps
from activation_storm.types import (
    LayerNumbers,
    ModelInfo,
    RunMetrics,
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

    def __init__(self):
        self.include_attention_calls: list[bool] = []
        self.include_logits_calls: list[bool] = []

    def architecture_text(self) -> str:
        return "FakeModel(\n  (layers): FakeStack()\n)"

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            id='tl:fake',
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
            target_position=1,
            target_token='hello',
            target_token_id=42,
            stages={
                -1: {'embeddings': torch.tensor([[-1.0, 0.0, 1.0, 0.5]])},
                0: {
                    'attn_out': torch.ones(1, 4),
                    'resid_after_attn': torch.ones(1, 4) * 2,
                    'mlp_out': torch.ones(1, 4) * 3,
                    'resid_after_mlp': torch.ones(1, 4) * 4,
                },
                1: {
                    'attn_out': torch.ones(1, 4) * 5,
                    'resid_after_attn': torch.ones(1, 4) * 6,
                    'mlp_out': torch.ones(1, 4) * 7,
                    'resid_after_mlp': torch.ones(1, 4) * 8,
                },
            },
            attentions={} if include_attention else None,
        )

    def compute_metrics(self, activations: Activations) -> RunMetrics:
        layers = []
        if activations.has_attention():
            layers = [
                LayerNumbers(
                    layer=0,
                    metrics={
                        'layer_variance': 1.5,
                        'kurtosis': 2.5,
                        'top_energy_share': 0.33,
                        'participation_ratio': 1.2,
                        'mean_entropy': 0.75,
                        'sink_mass': 0.2,
                        'sink_head_ratio': 0.5,
                        'logit_shift_rms': 1.1,
                    },
                    top_tokens=[
                        TopToken(token_id=1, token='world', logit=3.5),
                        TopToken(token_id=2, token='there', logit=2.25),
                    ],
                ),
                LayerNumbers(
                    layer=1,
                    metrics={
                        'layer_variance': 1.9,
                        'kurtosis': 2.9,
                        'top_energy_share': 0.4,
                        'participation_ratio': 1.4,
                        'mean_entropy': 0.55,
                        'sink_mass': 0.15,
                        'sink_head_ratio': 0.25,
                        'logit_shift_rms': 0.8,
                    },
                    top_tokens=[
                        TopToken(token_id=3, token='again', logit=1.75),
                    ],
                ),
            ]
        return RunMetrics(
            model=self.model_info(),
            prompt=activations.prompt,
            rendered_prompt=activations.rendered_prompt,
            tokens=activations.tokens,
            prompt_token_mask=activations.prompt_token_mask,
            target_position=activations.target_position,
            target_token=activations.target_token,
            target_token_id=activations.target_token_id,
            layers=layers,
        )


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.static_dir = Path(self.tempdir.name) / 'static'
        self.static_dir.mkdir()
        static_dir = self.static_dir
        (static_dir / 'index.html').write_text('<h1>ok</h1>', encoding='utf-8')
        self.fake_adapter = FakeAdapter()
        self.log_dir = Path(self.tempdir.name) / 'logs'
        self.app = ActivationStormApp(static_dir=static_dir, registry={'tl:fake': self.fake_adapter}, log_dir=self.log_dir)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_models_payload(self):
        payload = self.app.models_payload()
        self.assertEqual(payload['default_model'], 'tl:fake')
        self.assertEqual(payload['models'][0]['stage_sequence'][0], 'embeddings')

    def test_analyze_validates_model(self):
        with self.assertRaises(ValueError):
            self.app.analyze({'model_id': 'missing', 'prompt': 'hello'})

    def test_analyze_returns_serializable_payload(self):
        payload = self.app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})
        self.assertEqual(payload['tokens'], ['hello'])
        self.assertEqual(payload['prompt_token_mask'], [True])
        self.assertEqual(payload['steps'][0]['stage'], 'embeddings')
        self.assertEqual(payload['steps'][1]['stage'], 'attn_out')
        self.assertEqual(payload['steps'][0]['rows'], 1)
        self.assertEqual(payload['target_position'], 1)
        self.assertEqual(payload['target_token'], 'hello')
        self.assertEqual(payload['layers'][0]['top_tokens'][0]['token'], 'world')
        self.assertEqual(payload['layers'][1]['layer'], 1)
        self.assertEqual(payload['layers'][0]['metrics']['kurtosis'], 2.5)
        self.assertEqual(self.fake_adapter.include_attention_calls[-1], True)
        self.assertEqual(self.fake_adapter.include_logits_calls[-1], True)
        self.assertEqual(list((Path(self.tempdir.name) / 'logs').glob('*')), [])

    def test_one_analyze_is_one_forward_pass(self):
        self.app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})

        self.assertEqual(len(self.fake_adapter.include_attention_calls), 1)
        self.assertEqual(len(self.fake_adapter.include_logits_calls), 1)

    def test_metric_catalog_matches_the_registry_display_hints(self):
        from activation_storm.metrics import list_metrics

        payload = self.app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})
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

            payload = self.app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})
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
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, save_runs=True, log_dir=self.log_dir)

        payload = app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})

        self.assertEqual(payload['target_token'], 'hello')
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
        self.assertEqual(record['layers'][0]['metrics']['kurtosis'], 2.5)

    def test_saving_failure_does_not_break_analysis(self):
        """A log the app cannot write must not take the answer away."""
        app = ActivationStormApp(
            static_dir=self.static_dir,
            registry={'tl:fake': self.fake_adapter},
            save_runs=True,
            # a file where the folder should be, so writing cannot work
            log_dir=self.static_dir / 'index.html',
        )

        payload = app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})

        self.assertEqual(payload['target_token'], 'hello')

    def test_architecture_payload_returns_model_printout(self):
        payload = self.app.architecture_payload('tl:fake')
        self.assertEqual(payload['model']['id'], 'tl:fake')
        self.assertIn('FakeModel', payload['architecture'])

    def test_architecture_payload_validates_model(self):
        with self.assertRaises(ValueError):
            self.app.architecture_payload('missing')

    def test_cross_inspect_runs_payload_reads_logged_metrics(self):
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, save_runs=True, log_dir=self.log_dir)
        app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})

        payload = app.cross_inspect_runs_payload()

        self.assertEqual(len(payload['runs']), 1)
        self.assertEqual(payload['runs'][0]['model_id'], 'tl:fake')
        self.assertEqual(payload['runs'][0]['prompt_preview'], 'hello')
        self.assertEqual(payload['runs'][0]['source'], 'gui')
        self.assertIsNone(payload['runs'][0]['batch_id'])

    def test_cross_inspect_analyze_payload_aggregates_selection(self):
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, save_runs=True, log_dir=self.log_dir)
        app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})
        app.analyze({'model_id': 'tl:fake', 'prompt': 'world'})

        # Runs now carry a generated id, so ask the page which runs it can see
        # rather than guessing a file name and line number.
        run_ids = [run['run_id'] for run in app.cross_inspect_runs_payload()['runs']]
        self.assertEqual(len(run_ids), 2)

        result = app.cross_inspect_analyze_payload({
            'mode': 'aggregate_selected',
            'run_ids': run_ids,
        })

        self.assertEqual(result['group_a']['run_count'], 2)
        self.assertIn('layer_variance', result['group_a']['metric_trends'])
        self.assertIn('metric_catalog', result)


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


if __name__ == '__main__':
    unittest.main()
