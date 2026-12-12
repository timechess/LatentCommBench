"""Stage-3 mismatch guard and reconstruction-preservation monitoring."""
from time import perf_counter

from recipe.DraftKV.reconstruction import (
    DraftKVReconstructionCollator, encode_reconstruction_record,
    make_no_fixed_point_mapping, token_reconstruction_stats,
)
from latentcommbench.eval.metrics import score


def preservation(current, baseline):
    max_nll = baseline['matched'] * 1.10
    min_gap = (baseline['zero'] - baseline['matched']) * .90
    return dict(
        matched_nll_within_limit=current['matched'] <= max_nll,
        causal_gap_within_limit=current['zero'] - current['matched'] >= min_gap,
        max_matched_nll=max_nll, min_zero_minus_matched_nll=min_gap,
    )


class OfficialStage3Mixin:
    def training_parameter_groups(self, settings):
        bridge = self.bridges['draft']
        return [dict(params=list(bridge.paths.parameters()), lr=settings['lr']),
                dict(params=list(bridge.gates.parameters()), lr=settings.get('gate_lr', settings['lr']))]

    def training_selection(self, settings):
        if self.official_stage3:
            return ('accuracy', 'max') if self.mc_training else ('matched', 'min')
        return super().training_selection(settings)

    def training_eligible(self, metrics, initial, settings):
        if not self.official_stage3:
            return True
        checks = preservation(metrics['replay_validation'], initial['replay_validation'])
        checks['eligible'] = checks['matched_nll_within_limit'] and checks['causal_gap_within_limit']
        metrics['reconstruction_baseline'] = initial['replay_validation']
        metrics['reconstruction_preservation'] = checks
        if settings.get('require_reconstruction_preservation', True):
            return checks['eligible']
        return True

    def training_metrics(self, groups, by_dataset, settings):
        if not self.official_stage3:
            return super().training_metrics(groups, by_dataset, settings)
        if self.mc_training or settings.get('reconstruction_replay') or not settings.get('generation_samples', 0):
            return {}
        # Use every held-out task, not the two-example collapse probe. The
        # generation budget and non-thinking template match final evaluation.
        correct = count = 0
        decoding = self.decoding.copy()
        self.decoding.update(temperature=0, top_p=1)
        try:
            for name, rows in groups.items():
                hits = 0
                started = perf_counter()
                print(f'[calibration] {name} generation: 0/{len(rows)}', flush=True)
                for offset in range(0, len(rows), settings['micro_batch']):
                    batch = rows[offset:offset + settings['micro_batch']]
                    texts = self.run([ex.task for ex in batch])
                    hits += sum(score(ex, text)['accuracy'] for ex, text in zip(batch, texts))
                    done = offset + len(batch)
                    print(f'[calibration] {name} generation: {done}/{len(rows)} '
                          f'accuracy={hits / done:.4f} elapsed={perf_counter() - started:.1f}s', flush=True)
                by_dataset[name]['accuracy'] = hits / len(rows)
                correct += hits
                count += len(rows)
        finally:
            self.decoding.clear()
            self.decoding.update(decoding)
        return {'accuracy': correct / count}

    def official_donors(self, train, validation):
        for index, split in enumerate((train, validation)):
            by_id = {ex.task.id: ex.task for ex in split}
            mapping = make_no_fixed_point_mapping(list(by_id), seed=71031 + index)
            self.donors.update({key: by_id[value] for key, value in mapping.items()})

    def official_replay_loss(self, examples, settings):
        sender, receiver = self.agents['sender'], self.agents['receiver']
        features = []
        for ex in examples:
            metadata = ex.metadata
            if 'draftkv_encoded' not in metadata:
                metadata['draftkv_encoded'] = encode_reconstruction_record(
                    metadata['draftkv_record'], receiver.tokenizer, sender.tokenizer,
                    **metadata['draftkv_lengths'])
            features.append(metadata['draftkv_encoded'])
        batch = DraftKVReconstructionCollator(receiver.tokenizer, sender.tokenizer)(features)
        packet = self.extract_packet(batch['sharer_input_ids'].to(sender.device),
                                     batch['sharer_attention_mask'].to(sender.device).bool(),
                                     batch['sharer_draft_mask'].to(sender.device).bool())
        def stats(memory):
            receiver.reset()
            ids = batch['receiver_input_ids'].to(receiver.device)
            mask = batch['receiver_attention_mask'].to(receiver.device)
            # Native upstream replay predicts the full assistant chat suffix,
            # including its terminator, with the exact original prompts.
            with self.inject(memory):
                out = receiver.forward(input_ids=ids, attention_mask=mask,
                                       use_cache=False, logits_to_keep=0, phase='reconstruction')
            return token_reconstruction_stats(out.logits, batch['labels'])
        matched = stats(packet)
        result = {'total': matched['sum'].sum() / matched['count'].sum(),
                  'matched': matched['mean'].mean()}
        if settings.get('validating'):
            result['zero'] = stats(None)['mean'].mean()
        return result
