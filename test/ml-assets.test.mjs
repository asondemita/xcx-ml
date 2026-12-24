/**
 * ml-assets.js (ライブラリの読みこみ元と読みこみ、コンテキスト消失の検知と復旧) のテスト。
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import env from './helpers/env.mjs';
import {
    DEFAULT_ASSETS_BASE_URL,
    assetsBaseURLFrom,
    getBackendGeneration,
    isBackendLost,
    loadScript,
    loadTensorFlow,
    reviveBackend
} from '../src/vm/extensions/block/ml-assets.js';

test('読みこみ元は、拡張機能本体の URL から dist/… を取り除いたものになる', () => {
    assert.equal(
        assetsBaseURLFrom('https://asondemita.github.io/xcx-ml/dist/xcx-ml.mjs'),
        'https://asondemita.github.io/xcx-ml/'
    );
});

test('学校向けの経路 (プロキシ) でも、ライブラリとモデルが同じプロキシを通る', () => {
    assert.equal(
        assetsBaseURLFrom('https://xcratch.699.jp/ext/?url=asondemita/xcx-ml/dist/xcx-ml.mjs'),
        'https://xcratch.699.jp/ext/?url=asondemita/xcx-ml/'
    );
});

test('形が合わない URL のときは、既定の配信元を使う', () => {
    for (const url of ['', null, undefined, 'https://example.com/xcx-ml.mjs', 'https://example.com/dist/a.js']) {
        assert.equal(assetsBaseURLFrom(url), DEFAULT_ASSETS_BASE_URL);
    }
    assert.equal(DEFAULT_ASSETS_BASE_URL, 'https://asondemita.github.io/xcx-ml/');
});

test('ライブラリを読む前は、コンテキスト消失の検知も復旧も何もしない', async () => {
    assert.equal(typeof globalThis.tf, 'undefined');
    assert.equal(isBackendLost(), false);
    await reviveBackend();
    assert.equal(getBackendGeneration(), 0);
});

test('スクリプトが読めないときは reject する', async () => {
    await assert.rejects(loadScript('https://other.invalid/a.js'), /Failed to load script/);
});

test('ネットが切れているとライブラリの読みこみは失敗し、つながれば次の呼び出しで読める', async () => {
    env.offline = true;
    await assert.rejects(loadTensorFlow(env.baseURL));
    assert.equal(typeof globalThis.tf, 'undefined');
    env.offline = false;
    await loadTensorFlow(env.baseURL);
    assert.equal(typeof globalThis.tf.tensor2d, 'function');
    assert.equal(typeof globalThis.knnClassifier.create, 'function');
});

test('同時に何度呼んでも、ライブラリを読むのは 1 回だけ', async () => {
    await Promise.all([loadTensorFlow(env.baseURL), loadTensorFlow(env.baseURL)]);
    await loadTensorFlow(env.baseURL);
    assert.deepEqual(env.loadedScripts, [
        `${env.baseURL}libs/tf.min.js`,
        `${env.baseURL}libs/knn-classifier.min.js`
    ]);
});

test('コンテキストが失われていなければ、復旧は何もしない', async () => {
    assert.equal(isBackendLost(), false);
    await reviveBackend();
    assert.equal(env.engineResets, 0);
    assert.equal(getBackendGeneration(), 0);
});

test('コンテキストが失われたら、エンジンを 1 回だけ初期化して世代を進める', async () => {
    const before = globalThis.tf.tensor1d([1, 2, 3]);
    env.loseContext();
    assert.equal(isBackendLost(), true);
    await Promise.all([reviveBackend(), reviveBackend()]);
    assert.equal(isBackendLost(), false);
    assert.equal(env.engineResets, 1);
    assert.equal(getBackendGeneration(), 1);
    // 前のテンソルは使えなくなるが、新しいテンソルは作れる
    assert.throws(() => before.dataSync());
    assert.deepEqual(Array.from(globalThis.tf.tensor1d([4, 5]).dataSync()), [4, 5]);
});
