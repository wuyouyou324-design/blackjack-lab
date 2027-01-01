import assert from 'node:assert/strict';
import test from 'node:test';
import { modelLabTranslations } from './modelLabTranslations.ts';
import { formatDeckLimitError, formatSoftSuffix, formatUnseenCardsLabel } from './translations.ts';

function collectKeys(obj: Record<string, unknown>, prefix = ''): string[] {
  const keys: string[] = [];
  for (const [k, v] of Object.entries(obj)) {
    const path = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === 'object' && !Array.isArray(v)) {
      keys.push(...collectKeys(v as Record<string, unknown>, path));
    } else {
      keys.push(path);
    }
  }
  return keys.sort();
}

test('modelLabTranslations keeps zh-TW and en key parity', () => {
  const zhKeys = collectKeys(modelLabTranslations['zh-TW'] as unknown as Record<string, unknown>);
  const enKeys = collectKeys(modelLabTranslations.en as unknown as Record<string, unknown>);
  assert.deepEqual(zhKeys, enKeys);
});

test('shared i18n formatting helpers return localized output', () => {
  assert.equal(formatSoftSuffix('zh-TW'), ' 軟');
  assert.equal(formatSoftSuffix('en'), ' Soft');
  assert.equal(formatUnseenCardsLabel(240, 'zh-TW'), '剩餘 240 張未見牌');
  assert.equal(formatUnseenCardsLabel(240, 'en'), '240 cards unseen');
  assert.match(formatDeckLimitError(6, 24, 'zh-TW'), /6 副牌/);
  assert.match(formatDeckLimitError(6, 24, 'en'), /6 deck\(s\)/);
});
