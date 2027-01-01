import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildCiBounds,
  computeTotalPages,
  formatBytes,
  formatDuration,
  formatNum,
  formatPct,
  formatShape,
  formatSigned,
  formatTimestamp,
  formatValueOrMissing,
} from './modelLabFormat.ts';

test('formatBytes formats bytes, KB, MB, and invalid inputs', () => {
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(2048), '2.0 KB');
  assert.equal(formatBytes(2 * 1024 * 1024), '2.00 MB');
  assert.equal(formatBytes(null), '—');
  assert.equal(formatBytes(-1), '—');
});

test('formatNum, formatSigned, and formatPct handle finite and missing values', () => {
  assert.equal(formatNum(0.012345, 4), '0.0123');
  assert.equal(formatNum(null), '—');
  assert.equal(formatSigned(0.05, 2), '+0.05');
  assert.equal(formatSigned(-0.05, 2), '-0.05');
  assert.equal(formatSigned(0, 2), '0.00');
  assert.equal(formatPct(0.954, 1), '95.4%');
  assert.equal(formatPct(undefined), '—');
});

test('formatDuration formats sub-second, seconds, and minutes', () => {
  assert.equal(formatDuration(0.25), '250 ms');
  assert.equal(formatDuration(41.54), '41.54 s');
  assert.equal(formatDuration(125), '2m 5s');
  assert.equal(formatDuration(null, 'Not provided'), 'Not provided');
});

test('formatTimestamp, formatValueOrMissing, and pagination helpers', () => {
  assert.equal(formatTimestamp('2027-01-01T04:50:41.123Z'), '2027-01-01 04:50:41');
  assert.equal(formatTimestamp(null, '未提供'), '未提供');
  assert.equal(formatValueOrMissing(null, '未提供'), '未提供');
  assert.equal(formatValueOrMissing('', 'Not provided'), 'Not provided');
  assert.equal(formatValueOrMissing(true, '—'), 'Yes');
  assert.equal(formatValueOrMissing(false, '—'), 'No');
  assert.equal(formatValueOrMissing(2026, '—'), '2026');
  assert.equal(computeTotalPages(0, 10), 1);
  assert.equal(computeTotalPages(29, 10), 3);
  assert.equal(formatShape([128, 41]), '[128 × 41]');
  assert.equal(buildCiBounds(0.0012, 0.0045, 4), '[0.0012, 0.0045]');
  assert.equal(buildCiBounds(null, 0.0045, 4), '—');
});
