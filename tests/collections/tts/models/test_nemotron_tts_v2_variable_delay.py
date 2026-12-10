# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import random
from types import SimpleNamespace

import pytest
import torch

from nemo.collections.tts.models.nemotron_tts.v2.base import (
    NemotronTTSBase,
    StreamingConfig,
    StreamingState,
    TrainingMode,
)
from nemo.collections.tts.models.nemotron_tts.v2.model import NemotronTTSModel
from nemo.collections.tts.modules.magpietts_inference.utils import _add_easy_magpie_args, _build_easy_magpie_config


def _make_stub_model(
    *,
    min_delay=3,
    max_delay=64,
    min_delay_prob=0.35,
    full_text_prob=0.35,
    min_audio_gap=0,
    max_audio_gap=3,
    single_turn_only=False,
    multiturn_min_delay=1,
    multiturn_max_delay=8,
    multiturn_min_delay_prob=0.35,
    pad_id=0,
    eos_id=2,
):
    stub = SimpleNamespace(
        cfg=SimpleNamespace(get=lambda k, d=None: True if k == "use_multiturn_dataset" else d),
        tokenizer=SimpleNamespace(pad=pad_id),
        variable_delay_min=min_delay,
        variable_delay_max=max_delay,
        variable_delay_min_prob=min_delay_prob,
        variable_delay_full_prob=full_text_prob,
        variable_delay_min_audio_gap=min_audio_gap,
        variable_delay_max_audio_gap=max_audio_gap,
        variable_delay_single_turn_only=single_turn_only,
        variable_delay_multiturn_min=multiturn_min_delay,
        variable_delay_multiturn_max=multiturn_max_delay,
        variable_delay_multiturn_min_prob=multiturn_min_delay_prob,
        pad_id=pad_id,
        eos_id=eos_id,
    )
    stub._compute_actual_text_lengths = NemotronTTSModel._compute_actual_text_lengths.__get__(stub, SimpleNamespace)
    return stub


def test_sample_variable_delays_single_and_multiturn_with_audio_gap():
    random.seed(1234)
    stub = _make_stub_model(
        min_delay=1,
        max_delay=64,
        min_audio_gap=0,
        max_audio_gap=3,
        single_turn_only=False,
        multiturn_min_delay=1,
        multiturn_max_delay=8,
    )

    # 3 single-turn cuts (lengths 2, 20, 100) and 2 multi-turn cuts (long timeline 200)
    text = torch.full((5, 200), 5, dtype=torch.long)
    text[0, 2:] = 0  # short single-turn length 2
    text[1, 20:] = 0
    text[2, 100:] = 0
    text_lens = torch.tensor([2, 20, 100, 200, 200], dtype=torch.long)
    tasks = ["tts", "tts", "tts", "duplex", "davidai_multiturn"]

    seen_st_gaps = set()
    seen_mt_gaps = set()
    seen_mt_delays = set()
    seen_st_full = False

    for _ in range(300):
        d_ph, d_aud = NemotronTTSModel._sample_variable_delays(
            stub, text=text, text_lens=text_lens, base_phoneme_delay=3, base_speech_delay=5, task=tasks
        )
        gaps = d_aud - d_ph

        # Short single-turn item (L=2) is clamped to <= 2, while audio gap still in [0, 3].
        assert 0 <= int(d_ph[0]) <= 2
        assert 0 <= int(gaps[0]) <= 3

        # Medium/long single-turn items stay within [1, min(L, 64)] and gap in [0, 3].
        assert 1 <= int(d_ph[1]) <= 20
        assert 1 <= int(d_ph[2]) <= 64
        if int(d_ph[2]) == 64:
            seen_st_full = True
        for idx in (0, 1, 2):
            seen_st_gaps.add(int(gaps[idx]))

        # Multi-turn items are capped to [1, 8] (never 64 or 200) with gap in [0, 3].
        for idx in (3, 4):
            assert 1 <= int(d_ph[idx]) <= 8
            assert 0 <= int(gaps[idx]) <= 3
            seen_mt_delays.add(int(d_ph[idx]))
            seen_mt_gaps.add(int(gaps[idx]))

    assert seen_st_gaps == {0, 1, 2, 3}
    assert seen_mt_gaps == {0, 1, 2, 3}
    assert seen_mt_delays == set(range(1, 9))
    assert seen_st_full


def test_sample_variable_delays_single_turn_only_preserves_multiturn_base():
    random.seed(42)
    stub = _make_stub_model(
        min_delay=1,
        max_delay=64,
        min_audio_gap=0,
        max_audio_gap=3,
        single_turn_only=True,
    )
    text = torch.full((2, 50), 5, dtype=torch.long)
    text_lens = torch.tensor([50, 50], dtype=torch.long)
    tasks = ["tts", "duplex"]

    for _ in range(50):
        d_ph, d_aud = NemotronTTSModel._sample_variable_delays(
            stub, text=text, text_lens=text_lens, base_phoneme_delay=3, base_speech_delay=5, task=tasks
        )
        assert int(d_ph[1]) == 3
        assert int(d_aud[1]) == 5


@pytest.mark.parametrize("audio_gap", [0, 1, 2, 3])
@pytest.mark.parametrize("trigger_early", [False, True])
def test_prepare_streaming_input_audio_gap_and_trigger(audio_gap, trigger_early):
    emb_dim = 8
    stub = SimpleNamespace(
        cfg=SimpleNamespace(embedding_dim=emb_dim, get=lambda k, d=None: d),
        phoneme_tokenizer=SimpleNamespace(bos_token_id=1, eos_token_id=2, pad=0),
        phoneme_stacking_factor=1,
        num_audio_codebooks=2,
        frame_stacking_factor=1,
        audio_bos_id=10,
        eos_id=99,
        tokenizer=SimpleNamespace(pad=0),
        embed_text_tokens=lambda x, **kw: torch.ones(x.size(0), x.size(1), emb_dim),
        embed_phoneme_tokens=lambda x: torch.full((x.size(0), 1, emb_dim), 2.0),
        embed_audio_tokens=lambda x: torch.full((x.size(0), 1, emb_dim), 4.0),
    )

    d_ph = 4
    cfg = StreamingConfig(
        batch_size=1,
        device=torch.device("cpu"),
        training_mode=TrainingMode(
            mode_idx=0,
            text_input_mode="streaming",
            streaming_phonemes_delay=d_ph,
            streaming_speech_delay=d_ph + audio_gap,
        ),
        use_cfg=False,
        cfg_scale=1.0,
        temperature=0.5,
        topk=10,
        phoneme_input_type="predicted",
        phoneme_sampling_method="argmax",
        dummy_context_embedding_unconditional=None,
        trigger_on_text_finished=trigger_early,
    )
    state = StreamingState(
        config=cfg,
        past_key_values=None,
        cache_seq_len=0,
        all_predictions=[],
        all_phoneme_predictions=[],
        context_audio_codes=None,
        context_audio_codes_lens=None,
        context_lens=torch.zeros(1, dtype=torch.long),
        full_context_embedding=torch.zeros(1, 1, emb_dim),
        full_context_lens=torch.zeros(1, dtype=torch.long),
        context_position=torch.zeros(1, dtype=torch.long),
        text_tokens_seen=torch.zeros(1, dtype=torch.long),
        turn_text_tokens_seen=torch.zeros(1, dtype=torch.long),
        phoneme_steps=torch.zeros(1, dtype=torch.long),
        audio_steps=torch.zeros(1, dtype=torch.long),
        phoneme_stream_ended=torch.zeros(1, dtype=torch.bool),
        phoneme_eos_detected=torch.zeros(1, dtype=torch.bool),
        text_finished=torch.zeros(1, dtype=torch.bool),
        finished=torch.zeros(1, dtype=torch.bool),
        last_hidden=None,
        last_phoneme_tokens=None,
        last_audio_codes=None,
        audio_prediction_start_idx=torch.full((1,), -1, dtype=torch.long),
        audio_prediction_end_idx=torch.full((1,), -1, dtype=torch.long),
        phoneme_prediction_start_idx=torch.full((1,), -1, dtype=torch.long),
        phoneme_prediction_end_idx=torch.full((1,), -1, dtype=torch.long),
    )

    # Feed a short 2-token utterance [5, EOS(99)], then None.
    ph_start = None
    aud_start = None
    for step in range(10):
        tok = torch.tensor([5]) if step == 0 else (torch.tensor([99]) if step == 1 else None)
        _, _, needs_ph, needs_aud = NemotronTTSBase._prepare_streaming_input(
            stub, state, text_tokens=tok, force_dropout_text=False
        )
        if needs_ph.item() and ph_start is None:
            ph_start = step
        if needs_aud.item() and aud_start is None:
            aud_start = step
        state.turn_text_tokens_seen += 1
        state.text_tokens_seen += 1
        state.phoneme_steps += needs_ph.long()
        state.audio_steps += needs_aud.long()

    if trigger_early:
        # EOS was seen at step 1 -> text_finished became True during step 1 -> phoneme triggers at step 2.
        assert ph_start == 2
        assert aud_start == 2 + audio_gap
    else:
        assert ph_start == d_ph
        assert aud_start == d_ph + audio_gap


def test_cli_parses_streaming_delay_and_audio_gap():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--use_cfg", action="store_true")
    parser.add_argument("--use_local_transformer", action="store_true")
    parser.add_argument("--tokenizer_name", type=str, default="english_phoneme")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--cfg_scale", type=float, default=2.5)
    parser.add_argument("--max_decoder_steps", type=int, default=1000)
    _add_easy_magpie_args(parser)
    args = parser.parse_args(["--streaming_delay", "6", "--streaming_audio_gap", "0"])
    cfg = _build_easy_magpie_config(args, model_type="v2")
    assert cfg.streaming_delay == 6
    assert cfg.streaming_audio_gap == 0
    ident = cfg.build_identifier()
    assert "Delay_6" in ident
    assert "Gap_0" in ident
