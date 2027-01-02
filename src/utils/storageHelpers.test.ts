import assert from 'node:assert/strict';
import test from 'node:test';
import { pickDefaultBet } from './multiplayerSession.ts';
import { EMPTY_TRAINER_STATS, loadTrainerStats, sanitizeTrainerStats } from './trainerStats.ts';

test('pickDefaultBet respects bankroll bounds and presets', () => {
  assert.equal(pickDefaultBet(1000), 50);
  assert.equal(pickDefaultBet(45), 25);
  assert.equal(pickDefaultBet(12), 10);
  assert.equal(pickDefaultBet(5), 5);
  assert.equal(pickDefaultBet(0), 50);
});

test('sanitizeTrainerStats validates shapes and caps mistake history', () => {
  assert.deepEqual(sanitizeTrainerStats(null), EMPTY_TRAINER_STATS);
  assert.deepEqual(sanitizeTrainerStats({ totalDecisions: NaN }), EMPTY_TRAINER_STATS);

  const manyMistakes = Array.from({ length: 20 }, (_, i) => ({
    id: `m-${i}`,
    playerKey: 'H16',
    dealerUpcard: '10',
    chosenAction: 'stand' as const,
    recommendedAction: 'hit' as const,
    evLossPercent: 3.1,
    playerCards: ['10', '6'],
  }));

  const cleaned = sanitizeTrainerStats({
    totalDecisions: 20,
    correctDecisions: 5,
    totalEvLossPercent: 12.4,
    mistakes: manyMistakes,
  });
  assert.equal(cleaned.totalDecisions, 20);
  assert.equal(cleaned.mistakes.length, 12);

  const clamped = sanitizeTrainerStats({
    totalDecisions: 3.9,
    correctDecisions: 9,
    totalEvLossPercent: 1.5,
    mistakes: [
      { ...manyMistakes[0], evLossPercent: Number.NaN },
      { bad: true },
      manyMistakes[1],
    ],
  });
  assert.equal(clamped.totalDecisions, 3);
  assert.equal(clamped.correctDecisions, 3);
  assert.equal(clamped.mistakes.length, 1);
  assert.equal(clamped.mistakes[0].id, 'm-1');
  assert.deepEqual(loadTrainerStats(), EMPTY_TRAINER_STATS);
});
