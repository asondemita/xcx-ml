/**
 * 画像分類器・音声分類器と、その共通部 (学習データの控え・書き出し・復元・復旧) のテスト。
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import env from './helpers/env.mjs';
import ImageClassifier from '../src/vm/extensions/block/image-classifier.js';
import AudioClassifier from '../src/vm/extensions/block/audio-classifier.js';
import KnnClassifierBase from '../src/vm/extensions/block/knn-classifier-base.js';

/**
 * 絵柄 0 を「りんご」、絵柄 1 を「みかん」として 3 回ずつ学習した画像分類器を作る。
 * @returns {Promise<ImageClassifier>} 学習ずみの分類器
 */
const trainedImageClassifier = async () => {
    const classifier = new ImageClassifier(env.baseURL);
    for (let i = 0; i < 3; i++) {
        await classifier.train(env.image(0, i * 0.1), 'りんご');
        await classifier.train(env.image(1, i * 0.1), 'みかん');
    }
    return classifier;
};

/**
 * 低い音を「ひくい」、高い音を「たかい」として 1 回ずつ学習した音声分類器を作る。
 * @returns {Promise<AudioClassifier>} 学習ずみの分類器
 */
const trainedAudioClassifier = async () => {
    const classifier = new AudioClassifier(env.baseURL);
    env.sound = 'low';
    await env.pumpAudioUntil(classifier.train('ひくい'));
    env.sound = 'high';
    await env.pumpAudioUntil(classifier.train('たかい'));
    return classifier;
};

const assertInvalid = (fn, pattern) => assert.throws(fn, error => {
    assert.equal(error.invalidDataset, true);
    assert.match(error.message, pattern);
    return true;
});

test('共通部だけでは、モデルを読みこめない', async () => {
    const base = new KnnClassifierBase('none', env.baseURL);
    await assert.rejects(base.load(), /not implemented/);
    assert.equal(base.isReady(), false);
});

test('作っただけでは、ライブラリもモデルも読みこまない', () => {
    const classifier = new ImageClassifier(env.baseURL);
    assert.equal(classifier.isReady(), false);
    assert.equal(classifier.hasExamples(), false);
    assert.equal(typeof globalThis.tf, 'undefined');
    assert.deepEqual(classifier.exportDataset(), {model: 'mobilenet_v2_050_224', labels: {}});
});

test('未学習のときの分類は、モデルを読みこまずに空文字列を返す', async () => {
    const classifier = new ImageClassifier(env.baseURL);
    assert.equal(await classifier.classify(env.image(0)), '');
    assert.equal(classifier.isReady(), false);
});

test('画像: 学習したラベルに分類できる', async () => {
    const classifier = await trainedImageClassifier();
    assert.equal(classifier.isReady(), true);
    assert.equal(classifier.hasExamples(), true);
    assert.equal(await classifier.classify(env.image(0, 0.05)), 'りんご');
    assert.equal(await classifier.classify(env.image(1, 0.05)), 'みかん');
    // モデルは拡張機能と同じ場所から読む
    const options = env.mobilenetLoads[env.mobilenetLoads.length - 1];
    assert.equal(options.modelUrl, `${env.baseURL}models/mobilenet_v2_050_224/model.json`);
    assert.equal(options.version, 2);
    assert.equal(options.alpha, 0.5);
});

test('画像: 学習と分類をくり返しても、テンソルが増え続けない', async () => {
    const classifier = await trainedImageClassifier();
    await classifier.classify(env.image(0));
    const before = globalThis.tf.memory().numTensors;
    for (let i = 0; i < 20; i++) {
        await classifier.classify(env.image(i % 2));
    }
    assert.equal(globalThis.tf.memory().numTensors, before);
    // 学習は、ラベルごとに 1 つのテンソルにまとめられる
    await classifier.train(env.image(0), 'りんご');
    await classifier.classify(env.image(0));
    assert.equal(globalThis.tf.memory().numTensors, before);
});

test('書き出した学習データは、ラベルごとに [例の数, 特徴量の長さ] の形になる', async () => {
    const classifier = await trainedImageClassifier();
    const data = classifier.exportDataset();
    assert.equal(data.model, 'mobilenet_v2_050_224');
    assert.deepEqual(Object.keys(data.labels), ['りんご', 'みかん']);
    for (const label of Object.keys(data.labels)) {
        const {shape, data: values} = data.labels[label];
        assert.deepEqual(shape, [3, 8]);
        assert.equal(values.length, 24);
        // 1 例ごとに長さ 1 のベクトルに正規化してある
        const norm = Math.hypot(...values.slice(0, 8));
        assert.ok(Math.abs(norm - 1) < 1e-5);
    }
    // JSON にして戻しても同じ
    assert.deepEqual(JSON.parse(JSON.stringify(data)), data);
});

test('CPU 側の控えは、KNN 分類器の中身と同じ', async () => {
    const classifier = await trainedImageClassifier();
    const exported = classifier.exportDataset();
    const dataset = classifier.knn.getClassifierDataset();
    for (const label of Object.keys(dataset)) {
        const fromKnn = Array.from(dataset[label].dataSync());
        const fromBackup = exported.labels[label].data;
        assert.deepEqual(dataset[label].shape, exported.labels[label].shape);
        fromKnn.forEach((value, i) => assert.ok(Math.abs(value - fromBackup[i]) < 1e-6));
    }
});

test('書き出した学習データを、別の分類器に復元できる', async () => {
    const data = JSON.parse(JSON.stringify((await trainedImageClassifier()).exportDataset()));
    const classifier = new ImageClassifier(env.baseURL);
    await classifier.importDataset(data);
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
    assert.equal(await classifier.classify(env.image(1)), 'みかん');
    assert.deepEqual(classifier.exportDataset(), data);
    // 復元したあとに学習を足せる
    for (let i = 0; i < 3; i++) {
        await classifier.train(env.image(2, i * 0.1), 'ぶどう');
    }
    assert.equal(await classifier.classify(env.image(2)), 'ぶどう');
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
});

test('復元は、今の学習内容を置きかえる', async () => {
    const data = (await trainedImageClassifier()).exportDataset();
    const classifier = new ImageClassifier(env.baseURL);
    for (let i = 0; i < 3; i++) {
        await classifier.train(env.image(0, i * 0.1), 'べつのなまえ');
    }
    await classifier.importDataset(data);
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
    assert.deepEqual(Object.keys(classifier.exportDataset().labels), ['りんご', 'みかん']);
});

test('例が無いデータの復元は、モデルを読みこまずに学習を消すだけ', async () => {
    const fresh = new ImageClassifier(env.baseURL);
    await fresh.importDataset({labels: {}});
    assert.equal(fresh.isReady(), false);
    const classifier = await trainedImageClassifier();
    await classifier.importDataset({model: 'mobilenet_v2_050_224', labels: {}});
    assert.equal(classifier.hasExamples(), false);
    assert.equal(await classifier.classify(env.image(0)), '');
});

test('リセットすると学習が消え、また学習できる', async () => {
    const classifier = await trainedImageClassifier();
    classifier.reset();
    assert.equal(classifier.hasExamples(), false);
    assert.equal(classifier.knn.getNumClasses(), 0);
    assert.equal(await classifier.classify(env.image(0)), '');
    assert.deepEqual(classifier.exportDataset().labels, {});
    for (let i = 0; i < 3; i++) {
        await classifier.train(env.image(1, i * 0.1), 'あたらしい');
    }
    assert.equal(await classifier.classify(env.image(0)), 'あたらしい');
});

test('モデルを読む前のリセットは、何も起こさない', () => {
    const classifier = new ImageClassifier(env.baseURL);
    classifier.reset();
    assert.equal(classifier.hasExamples(), false);
    assert.equal(classifier.isReady(), false);
});

test('形が正しくない学習データは、invalidDataset の印が付いたエラーになる', async () => {
    const classifier = new ImageClassifier(env.baseURL);
    const model = 'mobilenet_v2_050_224';
    assertInvalid(() => classifier.decodeDataset(null), /invalid learning data format/);
    assertInvalid(() => classifier.decodeDataset({}), /invalid learning data format/);
    assertInvalid(() => classifier.decodeDataset({model, labels: null}), /invalid learning data format/);
    assertInvalid(
        () => classifier.decodeDataset({model: 'other_model', labels: {a: {shape: [1, 2], data: [1, 0]}}}),
        /incompatible model: other_model/
    );
    assertInvalid(() => classifier.decodeDataset({model, labels: {a: null}}), /invalid examples/);
    assertInvalid(() => classifier.decodeDataset({model, labels: {a: {shape: [1, 2]}}}), /invalid examples/);
    assertInvalid(() => classifier.decodeDataset({model, labels: {a: {data: [1, 0]}}}), /invalid examples/);
    // 数が合わない・2 次元でない・数でない
    assertInvalid(() => classifier.decodeDataset({model, labels: {a: {shape: [2, 2], data: [1, 0]}}}), /invalid shape/);
    assertInvalid(() => classifier.decodeDataset({model, labels: {a: {shape: [2], data: [1, 0]}}}), /invalid shape/);
    assertInvalid(() => classifier.decodeDataset({model, labels: {a: {shape: [0, 2], data: []}}}), /invalid shape/);
    assertInvalid(
        () => classifier.decodeDataset({model, labels: {a: {shape: [1, 2], data: [1, 'x']}}}),
        /invalid shape/
    );
    // ラベルによって特徴量の長さがちがう
    assertInvalid(
        () => classifier.decodeDataset({
            model,
            labels: {a: {shape: [1, 2], data: [1, 0]}, b: {shape: [1, 3], data: [1, 0, 0]}}
        }),
        /inconsistent size/
    );
});

test('形が正しくないデータの復元に失敗しても、今の学習内容は残る', async () => {
    const classifier = await trainedImageClassifier();
    const before = classifier.exportDataset();
    await assert.rejects(classifier.importDataset({
        model: 'mobilenet_v2_050_224',
        labels: {a: {shape: [1, 8], data: [1, 0, 0, 0, 0, 0, 0, 0]}, b: {shape: [3, 8], data: [1]}}
    }));
    assert.deepEqual(classifier.exportDataset(), before);
    assert.equal(await classifier.classify(env.image(1)), 'みかん');
});

test('ネットが切れていてモデルを読めないときの復元は失敗し、つながれば復元できる', async () => {
    const data = (await trainedImageClassifier()).exportDataset();
    const classifier = new ImageClassifier(env.baseURL);
    env.offline = true;
    try {
        await assert.rejects(classifier.importDataset(data), error => !error.invalidDataset);
        assert.equal(classifier.hasExamples(), false);
        assert.equal(classifier.isReady(), false);
    } finally {
        env.offline = false;
    }
    await classifier.importDataset(data);
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
});

test('コンテキストが失われても、控えから学習データを載せ直して分類を続けられる', async () => {
    const classifier = await trainedImageClassifier();
    const before = classifier.exportDataset();
    const loads = env.mobilenetLoads.length;
    const resets = env.engineResets;
    env.loseContext();
    assert.equal(classifier.isStale(), true);
    assert.equal(classifier.hasExamples(), true);
    assert.equal(await classifier.classify(env.image(1)), 'みかん');
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
    assert.equal(env.engineResets, resets + 1);
    // モデルは 1 回だけ読み直す
    assert.equal(env.mobilenetLoads.length, loads + 1);
    assert.equal(classifier.isStale(), false);
    assert.deepEqual(classifier.exportDataset(), before);
    // 続けて学習もできる
    for (let i = 0; i < 3; i++) {
        await classifier.train(env.image(2, i * 0.1), 'ぶどう');
    }
    assert.equal(await classifier.classify(env.image(2)), 'ぶどう');
});

test('コンテキストが失われた直後の学習でも、前の学習が残る', async () => {
    const classifier = await trainedImageClassifier();
    env.loseContext();
    await classifier.train(env.image(0, 0.3), 'りんご');
    assert.equal(classifier.exportDataset().labels['りんご'].shape[0], 4);
    assert.equal(classifier.exportDataset().labels['みかん'].shape[0], 3);
    assert.equal(await classifier.classify(env.image(1)), 'みかん');
});

test('コンテキストが失われていても、学習データは書き出せて、リセットもできる', async () => {
    const classifier = await trainedImageClassifier();
    const before = classifier.exportDataset();
    const other = await trainedImageClassifier();
    env.loseContext();
    assert.deepEqual(classifier.exportDataset(), before);
    other.reset();
    assert.equal(other.hasExamples(), false);
    // 載せ直したあと、リセットした方は空のまま
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
    assert.equal(await other.classify(env.image(0)), '');
    for (let i = 0; i < 3; i++) {
        await other.train(env.image(1, i * 0.1), 'あと');
    }
    assert.equal(await other.classify(env.image(0)), 'あと');
});

test('復旧のときにネットが切れていても学習は消えず、つながれば分類に戻れる', async () => {
    const classifier = await trainedImageClassifier();
    const before = classifier.exportDataset();
    env.loseContext();
    env.offline = true;
    try {
        await assert.rejects(classifier.classify(env.image(0)));
        assert.equal(classifier.hasExamples(), true);
        assert.deepEqual(classifier.exportDataset(), before);
    } finally {
        env.offline = false;
    }
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
    assert.deepEqual(classifier.exportDataset(), before);
});

test('ほかの分類器が復旧をすませたあとでも、自分のモデルと学習データを載せ直す', async () => {
    const first = await trainedImageClassifier();
    const second = await trainedImageClassifier();
    env.loseContext();
    assert.equal(await first.classify(env.image(0)), 'りんご');
    // この時点でコンテキストは新しくなっているが、second の中身は古いまま
    assert.equal(second.isStale(), true);
    assert.equal(await second.classify(env.image(1)), 'みかん');
});

test('コンテキストが失われている間に復元しても、次に使うときに載る', async () => {
    const data = (await trainedImageClassifier()).exportDataset();
    const classifier = new ImageClassifier(env.baseURL);
    for (let i = 0; i < 3; i++) {
        await classifier.train(env.image(3, i * 0.1), 'まえの');
    }
    env.loseContext();
    classifier.setExamples(classifier.decodeDataset(data));
    assert.equal(await classifier.classify(env.image(0)), 'りんご');
    assert.deepEqual(Object.keys(classifier.exportDataset().labels), ['りんご', 'みかん']);
});

test('音: マイクは使うまで起動せず、起動は 1 回だけ', async () => {
    const classifier = new AudioClassifier(env.baseURL);
    const streams = env.streams.length;
    assert.equal(classifier.isListening(), false);
    assert.equal(await classifier.classify(), '');
    assert.equal(env.streams.length, streams);
    await Promise.all([classifier.startMicrophone(), classifier.startMicrophone()]);
    await classifier.startMicrophone();
    assert.equal(env.streams.length, streams + 1);
    assert.equal(classifier.isListening(), true);
    classifier.stopMicrophone();
});

test('音: 2 秒の録音を 1 秒の窓 3 つに切り出して学習し、分類できる', async () => {
    const classifier = await trainedAudioClassifier();
    const data = classifier.exportDataset();
    assert.equal(data.model, 'speech_commands_18w');
    assert.deepEqual(Object.keys(data.labels), ['ひくい', 'たかい']);
    assert.equal(data.labels['ひくい'].shape[0], 3);
    assert.equal(data.labels['たかい'].shape[0], 3);
    assert.equal(
        env.speechModelLoads[env.speechModelLoads.length - 1],
        `${env.baseURL}models/speech_commands_18w/model.json`
    );
    env.sound = 'low';
    env.pumpAudio(50);
    assert.equal(await classifier.classify(), 'ひくい');
    env.sound = 'high';
    env.pumpAudio(50);
    assert.equal(await classifier.classify(), 'たかい');
    classifier.stopMicrophone();
});

test('音: 録音の進み具合が 0 から 1 まで伝わる', async () => {
    const classifier = new AudioClassifier(env.baseURL);
    const progress = [];
    env.sound = 'low';
    await env.pumpAudioUntil(classifier.train('ひくい', ratio => progress.push(ratio)));
    assert.equal(progress.length, 86);
    assert.ok(progress[0] > 0 && progress[0] < 0.05);
    assert.equal(progress[progress.length - 1], 1);
    assert.ok(progress.every((ratio, i) => i === 0 || ratio >= progress[i - 1]));
    assert.ok(Math.abs(classifier.trainDuration - 1997) < 1);
    classifier.stopMicrophone();
});

test('音: 無音のフレームは捨て、直近 2 秒分だけ持つ', async () => {
    const classifier = new AudioClassifier(env.baseURL);
    await classifier.startMicrophone();
    env.sound = 'silence';
    env.pumpAudio(10);
    assert.equal(classifier.frames.length, 0);
    env.sound = 'low';
    env.pumpAudio(200);
    assert.equal(classifier.frames.length, 86);
    assert.equal(classifier.frames[0].length, 232);
    assert.equal(classifier.frameCount, 200);
    classifier.stopMicrophone();
});

test('音: マイクを起動した直後 (1 秒分たまる前) の分類は空文字列', async () => {
    const classifier = await trainedAudioClassifier();
    classifier.stopMicrophone();
    env.sound = 'low';
    assert.equal(await classifier.classify(), '');
    assert.equal(classifier.isListening(), true);
    env.pumpAudio(42);
    assert.equal(await classifier.classify(), '');
    env.pumpAudio(1);
    assert.equal(await classifier.classify(), 'ひくい');
    classifier.stopMicrophone();
});

test('音: マイクを止めると、ストリームと AudioContext を閉じ、録音待ちは失敗で終わる', async () => {
    const classifier = new AudioClassifier(env.baseURL);
    await classifier.prepare();
    const stream = env.streams[env.streams.length - 1];
    const context = env.audioContexts[env.audioContexts.length - 1];
    const training = classifier.train('とちゅう');
    await env.sleep(5);
    env.pumpAudio(10);
    classifier.stopMicrophone();
    await assert.rejects(training, /microphone is stopped/);
    assert.equal(classifier.isListening(), false);
    assert.equal(stream.track.stopped, true);
    assert.equal(context.closed, true);
    assert.equal(context.processor.disconnected, true);
    assert.equal(classifier.frames.length, 0);
    assert.equal(classifier.hasExamples(), false);
});

test('音: マイクが許可されないときは失敗し、許可されれば次は起動できる', async () => {
    const classifier = new AudioClassifier(env.baseURL);
    env.microphoneDenied = true;
    try {
        await assert.rejects(classifier.startMicrophone(), /NotAllowedError/);
        assert.equal(classifier.isListening(), false);
    } finally {
        env.microphoneDenied = false;
    }
    await classifier.startMicrophone();
    assert.equal(classifier.isListening(), true);
    classifier.stopMicrophone();
});

test('音: 学習データを書き出して、別の分類器に復元できる', async () => {
    const trained = await trainedAudioClassifier();
    trained.stopMicrophone();
    const data = JSON.parse(JSON.stringify(trained.exportDataset()));
    const classifier = new AudioClassifier(env.baseURL);
    await classifier.importDataset(data);
    // 復元だけではマイクを起動しない
    assert.equal(classifier.isListening(), false);
    assert.deepEqual(classifier.exportDataset(), data);
    await classifier.startMicrophone();
    env.sound = 'high';
    env.pumpAudio(50);
    assert.equal(await classifier.classify(), 'たかい');
    classifier.stopMicrophone();
});

test('音: 画像の学習データは復元できない (モデルがちがう)', async () => {
    const data = (await trainedImageClassifier()).exportDataset();
    const classifier = new AudioClassifier(env.baseURL);
    await assert.rejects(classifier.importDataset(data), error => error.invalidDataset === true);
});

test('音: コンテキストが失われても、控えから載せ直して分類を続けられる', async () => {
    const classifier = await trainedAudioClassifier();
    const before = classifier.exportDataset();
    const loads = env.speechModelLoads.length;
    env.loseContext();
    env.sound = 'low';
    env.pumpAudio(50);
    assert.equal(await classifier.classify(), 'ひくい');
    assert.equal(env.speechModelLoads.length, loads + 1);
    assert.deepEqual(classifier.exportDataset(), before);
    classifier.stopMicrophone();
});
