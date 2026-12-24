/**
 * 拡張機能の一覧に出るカード (entry) と、翻訳ファイルのテスト。
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import entry from '../src/gui/lib/libraries/extensions/entry/index.jsx';
import version from '../src/gui/lib/libraries/extensions/entry/version.js';
import entryTranslations from '../src/gui/lib/libraries/extensions/entry/translations.json';
import blockTranslations from '../src/vm/extensions/block/translations.json';

const readText = relativePath => readFileSync(new URL(relativePath, import.meta.url), 'utf8');
const packageJson = JSON.parse(readText('../package.json'));

/**
 * ソースの中の formatMessage の id (xcxml.…) を集める。
 * @param {string} relativePath - テストファイルからの相対パス
 * @returns {Array<string>} id の一覧
 */
const messageIds = relativePath => [...new Set(
    [...readText(relativePath).matchAll(/id: '(xcxml\.[^']+)'/g)].map(match => match[1])
)];

test('拡張 ID は xcxml、配信 URL のモジュール名は xcx-ml', () => {
    assert.equal(entry.extensionId, 'xcxml');
    assert.equal(entry.extensionURL, 'https://asondemita.github.io/xcx-ml/dist/xcx-ml.mjs');
    assert.match(packageJson.scripts.build, /--module=xcx-ml /);
    assert.match(packageJson.scripts.register, /--id=xcxml /);
});

test('一覧の説明文の末尾に、package.json と同じバージョンが出る', () => {
    assert.equal(version, packageJson.version);
    entry.setFormatMessage(message => entryTranslations.ja[message.id] || message.defaultMessage);
    assert.ok(entry.description.endsWith(` (v${packageJson.version})`));
    assert.equal(entry.name, entryTranslations.ja['xcxml.entry.name']);
    assert.equal(entry.translationMap, entryTranslations);
});

test('一覧カードの文言は、どの言語にも翻訳がある', () => {
    const ids = messageIds('../src/gui/lib/libraries/extensions/entry/index.jsx');
    assert.ok(ids.length >= 2);
    for (const locale of ['en', 'ja', 'ja-Hira']) {
        for (const id of ids) {
            assert.equal(typeof entryTranslations[locale][id], 'string', `${locale} に ${id} が無い`);
        }
    }
});

test('ブロックの文言は、どの言語にも翻訳があり、使っていない翻訳は無い', () => {
    const ids = messageIds('../src/vm/extensions/block/index.js').sort();
    assert.ok(ids.includes('xcxml.loadFailed'));
    for (const locale of ['en', 'ja', 'ja-Hira']) {
        assert.deepEqual(Object.keys(blockTranslations[locale]).sort(), ids, `${locale} の翻訳がソースと合わない`);
        for (const id of ids) {
            assert.ok(blockTranslations[locale][id].trim() !== '', `${locale} の ${id} が空`);
        }
    }
});

test('英語の翻訳は、ソースに書いた既定の文言と同じ', async () => {
    const {default: env} = await import('./helpers/env.mjs');
    const {default: ExtensionBlocks} = await import('../src/vm/extensions/block/index.js');
    const seen = {};
    const runtime = env.makeRuntime(blockTranslations, 'en');
    const formatMessage = message => {
        seen[message.id] = message.default;
        return message.default;
    };
    formatMessage.setup = runtime.formatMessage.setup;
    runtime.formatMessage = formatMessage;
    new ExtensionBlocks(runtime).getInfo();
    assert.ok(Object.keys(seen).length > 10);
    for (const id of Object.keys(seen).filter(key => key.startsWith('xcxml.'))) {
        assert.equal(blockTranslations.en[id], seen[id], id);
    }
});
