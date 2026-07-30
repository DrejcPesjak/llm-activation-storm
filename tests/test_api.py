from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from activation_storm.activations import Activations
from activation_storm.api import ActivationStormApp
from activation_storm.logger import LoggerConfig, RunLogger
from activation_storm.types import (
    FlowStep,
    LayerNumbers,
    ModelInfo,
    RunMetrics,
    TopToken,
)


FAKE_STEPS = [
    FlowStep(
        step_index=0,
        layer_index=-1,
        stage_id='embeddings',
        stage_label='EMB',
        rows=1,
        cols=4,
        scale=1.0,
        encoded_field='AAAA',
    ),
    FlowStep(
        step_index=1,
        layer_index=0,
        stage_id='attn_out',
        stage_label='ATTN',
        rows=1,
        cols=4,
        scale=1.0,
        encoded_field='AAAA',
    ),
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
            stage_sequence=['embeddings', 'attn_out', 'resid_after_attn', 'mlp_out', 'resid_after_mlp'],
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
            stages={},
            attentions={} if include_attention else None,
            steps=list(FAKE_STEPS),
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


class BrokenLogger:
    def log_metrics(self, **_kwargs):
        raise RuntimeError("log write failed")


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
        self.assertEqual(payload['steps'][0]['stage_id'], 'embeddings')
        self.assertEqual(payload['steps'][1]['stage_id'], 'attn_out')
        self.assertEqual(payload['steps'][0]['rows'], 1)
        self.assertEqual(payload['target_position'], 1)
        self.assertEqual(payload['target_token'], 'hello')
        self.assertEqual(payload['layer_analysis'], [])
        self.assertEqual(self.fake_adapter.include_attention_calls[-1], False)
        self.assertEqual(self.fake_adapter.include_logits_calls[-1], False)
        self.assertEqual(list((Path(self.tempdir.name) / 'logs').glob('*')), [])

    def test_layer_analysis_payload_returns_analysis_only(self):
        payload = self.app.layer_analysis_payload({'model_id': 'tl:fake', 'prompt': 'hello'})
        self.assertEqual(payload['target_token'], 'hello')
        self.assertEqual(payload['layer_analysis'][0]['top_tokens'][0]['token'], 'world')
        self.assertEqual(payload['layer_analysis'][1]['layer_index'], 1)
        self.assertEqual(payload['layer_analysis'][0]['activation_metrics']['kurtosis'], 2.5)
        self.assertEqual(self.fake_adapter.include_attention_calls[-1], True)
        self.assertEqual(self.fake_adapter.include_logits_calls[-1], True)

    def test_layer_analysis_payload_logs_metrics_record(self):
        log_dir = Path(self.tempdir.name) / 'logs'
        logger = RunLogger(LoggerConfig(log_dir=log_dir, enabled=True), session_stamp="2026-03-30_12-00")
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, logger=logger)

        payload = app.layer_analysis_payload({'model_id': 'tl:fake', 'prompt': 'hello', 'include_special_tokens': True})

        self.assertEqual(payload['target_token'], 'hello')
        files = list(log_dir.glob('metrics_2026-03-30_12-00.jsonl'))
        self.assertEqual(len(files), 1)
        lines = files[0].read_text(encoding='utf-8').strip().splitlines()
        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record['log_type'], 'metrics')
        self.assertEqual(record['model']['id'], 'tl:fake')
        self.assertEqual(record['request']['prompt'], 'hello')
        self.assertTrue(record['request']['include_special_tokens'])
        self.assertEqual(record['context']['tokens'], ['hello'])
        self.assertEqual(record['metrics']['layer_analysis'][0]['layer_index'], 0)

    def test_analyze_does_not_log_metrics_record(self):
        log_dir = Path(self.tempdir.name) / 'logs'
        logger = RunLogger(LoggerConfig(log_dir=log_dir, enabled=True), session_stamp="2026-03-30_12-00")
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, logger=logger)

        app.analyze({'model_id': 'tl:fake', 'prompt': 'hello'})

        self.assertEqual(list(log_dir.glob('*.jsonl')), [])

    def test_logging_failure_does_not_break_layer_analysis(self):
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, logger=BrokenLogger())

        payload = app.layer_analysis_payload({'model_id': 'tl:fake', 'prompt': 'hello'})

        self.assertEqual(payload['target_token'], 'hello')

    def test_architecture_payload_returns_model_printout(self):
        payload = self.app.architecture_payload('tl:fake')
        self.assertEqual(payload['model']['id'], 'tl:fake')
        self.assertIn('FakeModel', payload['architecture'])

    def test_architecture_payload_validates_model(self):
        with self.assertRaises(ValueError):
            self.app.architecture_payload('missing')

    def test_cross_inspect_runs_payload_reads_logged_metrics(self):
        logger = RunLogger(LoggerConfig(log_dir=self.log_dir, enabled=True), session_stamp="2026-03-30_12-00")
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, logger=logger, log_dir=self.log_dir)
        app.layer_analysis_payload({'model_id': 'tl:fake', 'prompt': 'hello'})

        payload = app.cross_inspect_runs_payload()

        self.assertEqual(len(payload['runs']), 1)
        self.assertEqual(payload['runs'][0]['model_id'], 'tl:fake')
        self.assertEqual(payload['runs'][0]['prompt_preview'], 'hello')

    def test_cross_inspect_analyze_payload_aggregates_selection(self):
        logger = RunLogger(LoggerConfig(log_dir=self.log_dir, enabled=True), session_stamp="2026-03-30_12-00")
        app = ActivationStormApp(static_dir=self.static_dir, registry={'tl:fake': self.fake_adapter}, logger=logger, log_dir=self.log_dir)
        app.layer_analysis_payload({'model_id': 'tl:fake', 'prompt': 'hello'})
        app.layer_analysis_payload({'model_id': 'tl:fake', 'prompt': 'world'})

        result = app.cross_inspect_analyze_payload({
            'mode': 'aggregate_selected',
            'run_ids': ['metrics_2026-03-30_12-00.jsonl:1', 'metrics_2026-03-30_12-00.jsonl:2'],
        })

        self.assertEqual(result['group_a']['run_count'], 2)
        self.assertIn('layer_variance', result['group_a']['metric_trends'])
        self.assertIn('metric_catalog', result)


if __name__ == '__main__':
    unittest.main()
