import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildLabUrl,
  isValidLabTab,
  isValidModelLabSubTab,
  parseLabRoute,
  sanitizeRouteModelId,
} from './routing.ts';

test('parseLabRoute parses valid query params and hash fallbacks', () => {
  assert.deepEqual(parseLabRoute('?tab=modelLab&sub=performance&model=v2_resnet_ensemble_5seed'), {
    tab: 'modelLab',
    subTab: 'performance',
    modelId: 'v2_resnet_ensemble_5seed',
  });
  assert.deepEqual(parseLabRoute('', '#nextMove'), {
    tab: 'nextMove',
    subTab: null,
    modelId: null,
  });
  assert.deepEqual(parseLabRoute('', '#tab=modelLab&sub=architecture&model=v2_dueling_double_dqn'), {
    tab: 'modelLab',
    subTab: 'architecture',
    modelId: 'v2_dueling_double_dqn',
  });
});

test('parseLabRoute rejects invalid tabs and path-traversal model IDs', () => {
  assert.deepEqual(parseLabRoute('?tab=hacked&sub=unknown&model=../etc/passwd'), {
    tab: null,
    subTab: null,
    modelId: null,
  });
  assert.equal(sanitizeRouteModelId('valid_model-1.2'), 'valid_model-1.2');
  assert.equal(sanitizeRouteModelId('../secret'), null);
  assert.equal(sanitizeRouteModelId('foo/bar'), null);
  assert.equal(sanitizeRouteModelId('a..b'), null);
  assert.equal(isValidLabTab('play'), true);
  assert.equal(isValidLabTab('invalid'), false);
  assert.equal(isValidModelLabSubTab('parameters'), true);
  assert.equal(isValidModelLabSubTab('nope'), false);
});

test('buildLabUrl produces clean URLs and preserves unrelated params', () => {
  assert.equal(buildLabUrl('/', '', { tab: 'play' }), '/');
  assert.equal(buildLabUrl('/', '?room=ABCD', { tab: 'play' }), '/?room=ABCD');
  assert.equal(
    buildLabUrl('/', '?tab=play', { tab: 'modelLab', subTab: 'performance', modelId: 'v2_resnet_ensemble_5seed' }),
    '/?tab=modelLab&sub=performance&model=v2_resnet_ensemble_5seed',
  );
  assert.equal(
    buildLabUrl('/', '?tab=modelLab&sub=performance&model=v2_resnet_ensemble_5seed', { tab: 'modelLab', subTab: 'explorer', modelId: null }),
    '/?tab=modelLab',
  );
  assert.equal(
    buildLabUrl('/', '?tab=modelLab&sub=performance&model=foo', { tab: 'nextMove' }),
    '/?tab=nextMove',
  );
});
