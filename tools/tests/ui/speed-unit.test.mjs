// node --test tools/tests/ui/speed-unit.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { speedUnit } from '../../../src/ui/speed-unit.ts';

const MPH = ['en-US', 'en', 'es-US', 'es-PR', 'en-GU', 'en-GB', 'cy', 'gd-GB', 'en-JE', 'en-IM', 'en-KY', 'en-GI', 'en-LR', 'en-Latn-US', 'en-US-u-hc-h23'];
const KMH = ['en-CA', 'en-AU', 'en-IE', 'en-IN', 'en-NZ', 'en-150', 'de', 'de-CH', 'pl', 'pl-PL', 'fr-FR', 'es', 'es-MX', 'pt-BR', 'ja', 'zh-Hans-CN', '', 'not a language'];
for (const l of MPH) test(`${l}: mph`, () => assert.equal(speedUnit(l).label, 'mph'));
for (const l of KMH) test(`${l || '(none)'}: km/h`, () => assert.equal(speedUnit(l).label, 'km/h'));
test('220 km/h is 137 mph', () => assert.equal(Math.round((220 / 3.6) * speedUnit('en-US').perMs), 137));
