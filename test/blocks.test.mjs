/**
 * ブロック本体 (index.js) のテスト。ランタイム・カメラ・マイク・画面は代役を使う。
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import env from './helpers/env.mjs';
import ExtensionBlocks, {blockClass} from '../src/vm/extensions/block/index.js';
import translations from '../src/vm/extensions/block/translations.json';

ExtensionBlocks.extensionURL = env.extensionURL;

/**
 * ブロックと、その下のランタイムの代役を作る。分類の間隔はテスト用に短くする。
 * @returns {{blocks: ExtensionBlocks, runtime: object, video: object}} ブロックとランタイム
 */
const setup = () => {
    const runtime = env.makeRuntime(translations);
    const blocks = new ExtensionBlocks(runtime);
    blocks.getInfo();
    blocks.mlLabelUpdateIntervalTime = 5;
    return {blocks, runtime, video: runtime.ioDevices.video};
};

/**
 * 絵柄 0 を「りんご」、絵柄 1 を「みかん」として 3 回ずつ学習する。
 * @param {object} context - setup() が返したもの
 */
const trainImages = async ({blocks, runtime}) => {
    for (let i = 0; i < 3; i++) {
        runtime.show(env.image(0, i * 0.1));
        await blocks.mlTrainLabel({LABEL: 'りんご'});
        runtime.show(env.image(1, i * 0.1));
        await blocks.mlTrainLabel({LABEL: 'みかん'});
    }
};

/**
 * マイクに切りかえ、低い音を「ひくい」、高い音を「たかい」として 1 回ずつ学習する。
 * @param {object} context - setup() が返したもの
 */
const trainSounds = async ({blocks}) => {
    blocks.setInputMode({INPUT: 'microphone'});
    env.sound = 'low';
    await env.pumpAudioUntil(blocks.mlTrainLabel({LABEL: 'ひくい'}));
    env.sound = 'high';
    await env.pumpAudioUntil(blocks.mlTrainLabel({LABEL: 'たかい'}));
};

/**
 * 「学習データを保存」を実行して、ダウンロードされた中身を返す。
 * @param {ExtensionBlocks} blocks - ブロック
 * @returns {Promise<object>} 保存された学習データ
 */
const save = async blocks => {
    const count = env.downloads.length;
    blocks.mlSaveData();
    assert.equal(env.downloads.length, count + 1);
    return env.lastDownload();
};

/**
 * @returns {Array<object>} 開いているモーダルのダイアログ (通知は非モーダルなので入らない)
 */
const modalDialogs = () => env.dialogs().filter(dialog => dialog.modal);

/**
 * 「学習データを読み込む」を実行し、ダイアログでファイルを選んで「読み込む」を押す。
 * @param {ExtensionBlocks} blocks - ブロック
 * @param {string|object} content - ファイルの中身 (オブジェクトは JSON にする)
 * @returns {Promise<?string>} エラーダイアログが出たときは、その文言 (出なければ null)
 */
const loadFile = async (blocks, content) => {
    const loading = blocks.mlLoadData();
    const dialog = modalDialogs().pop();
    const [input] = dialog.findAll('input');
    const [, loadButton] = dialog.findAll('button');
    const text = typeof content === 'string' ? content : JSON.stringify(content);
    input.files = [{text: async () => text}];
    loadButton.onclick();
    await loading;
    return closeErrorDialog();
};

/**
 * エラーダイアログが出ていれば、文言を読んで閉じる。
 * @returns {Promise<?string>} 文言 (出ていなければ null)
 */
const closeErrorDialog = async () => {
    const dialog = modalDialogs().pop();
    if (!dialog) return null;
    const [closeButton] = dialog.findAll('button');
    const [face] = dialog.findAll('div');
    closeButton.onclick();
    await env.sleep(1);
    assert.equal(env.dialogs().includes(dialog), false);
    return face.innerHTML;
};

/**
 * ラベルが期待の値になるまで「ラベル」ブロックを呼び続ける (モニターが毎フレーム読むのと同じ)。
 * @param {ExtensionBlocks} blocks - ブロック
 * @param {string} expected - 期待するラベル
 * @returns {Promise<number>} 呼んだ回数
 */
const waitForLabel = async (blocks, expected) => {
    for (let i = 1; i <= 200; i++) {
        if (await blocks.mlLabel() === expected) return i;
        await env.sleep(2);
    }
    throw new Error(`label did not become ${expected}`);
};

test('公開ずみのブロックの opcode と種類が変わっていない', () => {
    const {blocks} = setup();
    const info = blocks.getInfo();
    assert.equal(info.id, 'xcxml');
    assert.equal(info.name, '機械学習');
    assert.equal(info.extensionURL, env.extensionURL);
    assert.equal(blockClass, ExtensionBlocks);
    assert.equal(ExtensionBlocks.EXTENSION_ID, 'xcxml');
    // 消したり名前を変えたりすると、前の版で保存したプロジェクトのブロックが動かなくなる
    const blockList = info.blocks.filter(block => typeof block === 'object');
    assert.deepEqual(info.blocks.filter(block => typeof block !== 'object'), ['---']);
    assert.deepEqual(blockList.map(block => [block.opcode, block.blockType]), [
        ['mlTrainLabel1', 'command'],
        ['mlTrainLabel2', 'command'],
        ['mlTrainLabel3', 'command'],
        ['mlTrainLabel', 'command'],
        ['mlLabel', 'reporter'],
        ['mlWhenLabelReceived', 'hat'],
        ['mlReset', 'command'],
        ['mlSaveData', 'command'],
        ['mlLoadData', 'command'],
        ['setInputMode', 'command'],
        ['videoToggle', 'command']
    ]);
    for (const block of blockList) {
        assert.equal(typeof blocks[block.opcode], 'function', block.opcode);
        assert.equal(typeof block.text, 'string');
    }
    assert.deepEqual(info.menus.INPUT.items.map(item => item.value), ['camera', 'microphone']);
    assert.deepEqual(info.menus.VIDEO_STATE.items.map(item => item.value), ['off', 'on', 'on-flipped']);
    assert.equal(blockList.find(block => block.opcode === 'mlTrainLabel').arguments.LABEL.defaultValue, '4');
    assert.equal(blockList.find(block => block.opcode === 'setInputMode').arguments.INPUT.menu, 'INPUT');
});

test('拡張を追加しただけでは、ライブラリもカメラもマイクも使わない', async () => {
    const {blocks, video} = setup();
    assert.equal(await blocks.mlLabel(), '');
    assert.equal(blocks.mlWhenLabelReceived({LABEL: '1'}), false);
    blocks.mlReset();
    blocks.mlSaveData();
    assert.equal(blocks.imageClassifier, null);
    assert.equal(blocks.audioClassifier, null);
    assert.equal(video.enableCount, 0);
    assert.equal(env.streams.length, 0);
    assert.equal(env.downloads.length, 0);
    assert.equal(typeof globalThis.tf, 'undefined');
});

test('初回の学習でセットアップの通知を出し、ライブラリを拡張と同じ場所から読む', async () => {
    const context = setup();
    const {blocks, runtime} = context;
    runtime.show(env.image(0));
    const training = blocks.mlTrainLabel1();
    const [notice] = env.dialogs();
    assert.equal(notice.open, true);
    assert.equal(notice.modal, false);
    assert.equal(notice.children[0].textContent, translations.ja['xcxml.setupNotice.message']);
    await training;
    assert.equal(blocks.notice, null);
    assert.ok(blocks.closingNotice);
    assert.deepEqual(env.loadedScripts, [
        `${env.baseURL}libs/tf.min.js`,
        `${env.baseURL}libs/knn-classifier.min.js`,
        `${env.baseURL}libs/mobilenet.min.js`
    ]);
    // 2 回目からは通知を出さない
    const dialogs = env.dialogs().length;
    await blocks.mlTrainLabel1();
    assert.equal(env.dialogs().length, dialogs);
    assert.equal(blocks.notice, null);
    assert.deepEqual(blocks.imageClassifier.exportDataset().labels['1'].shape, [2, 8]);
});

test('ラベル 1〜3 と、名前を付けたラベルを学習して、分類できる', async () => {
    const {blocks, runtime} = setup();
    const train = [
        () => blocks.mlTrainLabel1(),
        () => blocks.mlTrainLabel2(),
        () => blocks.mlTrainLabel3(),
        () => blocks.mlTrainLabel({LABEL: '  ねこ  '})
    ];
    for (let i = 0; i < 3; i++) {
        for (let pattern = 0; pattern < 4; pattern++) {
            runtime.show(env.image(pattern, i * 0.1));
            await train[pattern]();
        }
    }
    // 前後の空白は取り除く
    assert.deepEqual(Object.keys(blocks.imageClassifier.exportDataset().labels), ['1', '2', '3', 'ねこ']);
    for (const [pattern, label] of [[0, '1'], [1, '2'], [2, '3'], [3, 'ねこ']]) {
        runtime.show(env.image(pattern));
        await waitForLabel(blocks, label);
    }
});

test('ラベル名が空のときは学習しない', async () => {
    const {blocks, video} = setup();
    assert.equal(blocks.mlTrainLabel({LABEL: ''}), null);
    assert.equal(blocks.mlTrainLabel({LABEL: '   '}), null);
    assert.equal(blocks.imageClassifier, null);
    assert.equal(video.enableCount, 0);
});

test('カメラが使えないときの学習は失敗を知らせ、学習は増えない', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, video} = context;
    const before = blocks.imageClassifier.exportDataset();
    video.provider = null;
    const originalError = console.error;
    const errors = [];
    console.error = error => errors.push(error);
    try {
        await blocks.mlTrainLabel({LABEL: 'りんご'});
    } finally {
        console.error = originalError;
    }
    assert.match(errors[0].message, /video input is not available/);
    assert.deepEqual(blocks.imageClassifier.exportDataset(), before);
});

test('カメラ画像のラベルは、同じ結果が 3 回続いてから切りかわる', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime} = context;
    runtime.show(env.image(0));
    // しばらく分類していなかったあとの 1 回目は、確定するまで待ってから返す
    assert.equal(await blocks.mlLabel(), 'りんご');
    // 映すものを変えても、1 回目・2 回目では切りかわらない
    runtime.show(env.image(1));
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'りんご');
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'りんご');
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'みかん');
    // 途中で別の結果がはさまると、数え直す
    runtime.show(env.image(0));
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'みかん');
    runtime.show(env.image(1));
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'みかん');
    runtime.show(env.image(0));
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'みかん');
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'みかん');
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'りんご');
});

test('短い間に続けて呼ばれたラベルは、分類し直さずに前の結果を返す', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime, video} = context;
    blocks.mlLabelUpdateIntervalTime = 10000;
    runtime.show(env.image(0));
    assert.equal(await blocks.mlLabel(), 'りんご');
    const count = video.enableCount;
    runtime.show(env.image(1));
    for (let i = 0; i < 10; i++) {
        assert.equal(blocks.mlLabel(), 'りんご');
    }
    assert.equal(video.enableCount, count);
});

test('同時に呼ばれたラベルは、1 つの分類にまとめる', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime} = context;
    runtime.show(env.image(1));
    const first = blocks.mlLabel();
    const second = blocks.mlLabel();
    assert.equal(first, second);
    assert.equal(await first, 'みかん');
    assert.equal(blocks.mlClassifyRequest, null);
});

test('しばらく分類していなかったあとは、前のラベルを捨ててから分類する', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime} = context;
    runtime.show(env.image(0));
    await waitForLabel(blocks, 'りんご');
    runtime.show(env.image(1));
    // 1 秒より長く分類していなかったことにする
    blocks.mlLabelUpdatedTime = Date.now() - 2000;
    const classifying = blocks.mlLabel();
    assert.equal(blocks.mlLastLabel, '');
    assert.equal(await classifying, 'みかん');
});

test('ハットブロックは、ラベルが指定したものになったら true を返す', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime} = context;
    runtime.show(env.image(0));
    assert.equal(blocks.mlWhenLabelReceived({LABEL: ''}), false);
    // 結果を待たずに比べるので、確定するまでは false
    assert.equal(blocks.mlWhenLabelReceived({LABEL: 'りんご'}), false);
    await waitForLabel(blocks, 'りんご');
    assert.equal(blocks.mlWhenLabelReceived({LABEL: ' りんご '}), true);
    assert.equal(blocks.mlWhenLabelReceived({LABEL: 'みかん'}), false);
    runtime.show(env.image(1));
    await waitForLabel(blocks, 'みかん');
    assert.equal(blocks.mlWhenLabelReceived({LABEL: 'みかん'}), true);
    assert.equal(blocks.mlWhenLabelReceived({LABEL: 'りんご'}), false);
});

test('「ビデオを切にする」の間は、ラベルが空になり、カメラを入れ直さない', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime, video} = context;
    runtime.show(env.image(0));
    await waitForLabel(blocks, 'りんご');
    blocks.videoToggle({VIDEO_STATE: 'off'});
    assert.equal(video.disableCount, 1);
    assert.equal(video.provider.enabled, false);
    const count = video.enableCount;
    assert.equal(blocks.mlLabel(), '');
    assert.equal(blocks.mlWhenLabelReceived({LABEL: 'りんご'}), false);
    await env.sleep(20);
    assert.equal(blocks.mlLabel(), '');
    assert.equal(video.enableCount, count);
    // 「入」にすると、分類をやり直す
    blocks.videoToggle({VIDEO_STATE: 'on'});
    assert.equal(video.mirror, true);
    assert.equal(blocks.mlLastLabel, '');
    await waitForLabel(blocks, 'りんご');
    blocks.videoToggle({VIDEO_STATE: 'on-flipped'});
    assert.equal(video.mirror, false);
});

test('ビデオを切ってあっても、学習するとカメラが入り直す', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime, video} = context;
    blocks.videoToggle({VIDEO_STATE: 'off'});
    runtime.show(env.image(0));
    await blocks.mlTrainLabel({LABEL: 'りんご'});
    assert.equal(video.provider.enabled, true);
    assert.equal(blocks.isVideoOff(), false);
    await waitForLabel(blocks, 'りんご');
});

test('分類をくり返している途中でビデオを切ると、そこでやめる', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks, runtime, video} = context;
    runtime.show(env.image(0));
    const classifying = blocks.mlLabel();
    blocks.videoToggle({VIDEO_STATE: 'off'});
    assert.equal(await classifying, '');
    assert.equal(video.provider.enabled, false);
});

test('マイクに切りかえて音を学習すると、録音のゲージを出し、音で分類できる', async () => {
    const context = setup();
    const {blocks, video} = context;
    blocks.setInputMode({INPUT: 'microphone'});
    env.sound = 'low';
    const training = blocks.mlTrainLabel({LABEL: 'ひくい'});
    assert.equal(blocks.notice.label.textContent, translations.ja['xcxml.setupNotice.message']);
    await env.pumpAudioUntil(training);
    const closing = blocks.closingNotice.dialog;
    assert.equal(closing.children[0].textContent, translations.ja['xcxml.listeningNotice.done']);
    assert.equal(closing.children[1].style.display, 'block');
    assert.equal(closing.children[1].children[0].style.width, '100%');
    env.sound = 'high';
    await env.pumpAudioUntil(blocks.mlTrainLabel({LABEL: 'たかい'}));
    env.pumpAudio(50);
    await waitForLabel(blocks, 'たかい');
    env.sound = 'low';
    env.pumpAudio(50);
    // 音は安定待ちをせず、1 回の分類で切りかわる
    await env.sleep(8);
    assert.equal(await blocks.mlLabel(), 'ひくい');
    // カメラは使わない
    assert.equal(video.enableCount, 0);
    assert.equal(blocks.imageClassifier, null);
    blocks.setInputMode({INPUT: 'camera'});
});

test('マイクが使えないときの学習は、失敗の文言を出す', async () => {
    const {blocks} = setup();
    blocks.setInputMode({INPUT: 'microphone'});
    env.microphoneDenied = true;
    const originalError = console.error;
    console.error = () => {};
    try {
        await blocks.mlTrainLabel({LABEL: 'おと'});
    } finally {
        console.error = originalError;
        env.microphoneDenied = false;
    }
    assert.equal(
        blocks.closingNotice.dialog.children[0].textContent,
        translations.ja['xcxml.setupNotice.failedMicrophone']
    );
    assert.equal(blocks.audioClassifier.hasExamples(), false);
});

test('入力を切りかえても、画像と音の学習は別々に残る。カメラに戻すとマイクが止まる', async () => {
    const context = setup();
    await trainImages(context);
    await trainSounds(context);
    const {blocks, runtime} = context;
    assert.equal(blocks.audioClassifier.isListening(), true);
    const stream = env.streams[env.streams.length - 1];
    env.sound = 'low';
    env.pumpAudio(50);
    await waitForLabel(blocks, 'ひくい');
    blocks.setInputMode({INPUT: 'camera'});
    assert.equal(blocks.audioClassifier.isListening(), false);
    assert.equal(stream.track.stopped, true);
    // 切りかえた直後に、前の入力のラベルが残らない
    assert.equal(blocks.mlLastLabel, '');
    runtime.show(env.image(1));
    await waitForLabel(blocks, 'みかん');
    // メニューに無い値はカメラとして扱う
    blocks.setInputMode({INPUT: 'unknown'});
    assert.equal(blocks.inputMode, 'camera');
    blocks.setInputMode({INPUT: 'microphone'});
    env.sound = 'high';
    // マイクは、分類が呼ばれたときに起動し直す
    await waitForLabel(blocks, '');
    env.pumpAudio(50);
    await waitForLabel(blocks, 'たかい');
    assert.deepEqual(Object.keys(blocks.imageClassifier.exportDataset().labels), ['りんご', 'みかん']);
    blocks.setInputMode({INPUT: 'camera'});
});

test('「学習をリセット」は、画像と音の両方を消す', async () => {
    const context = setup();
    await trainImages(context);
    await trainSounds(context);
    const {blocks} = context;
    blocks.setInputMode({INPUT: 'camera'});
    blocks.mlReset();
    assert.equal(blocks.imageClassifier.hasExamples(), false);
    assert.equal(blocks.audioClassifier.hasExamples(), false);
    assert.equal(blocks.mlLastLabel, '');
    assert.equal(await blocks.mlLabel(), '');
});

test('「学習データを保存」は、画像と音をまとめた version 2 の JSON をダウンロードする', async () => {
    const context = setup();
    await trainImages(context);
    await trainSounds(context);
    const {blocks} = context;
    blocks.setInputMode({INPUT: 'camera'});
    const data = await save(blocks);
    assert.match(env.downloads[env.downloads.length - 1].name, /^xcx-ml-\d+\.json$/);
    assert.deepEqual(Object.keys(data), ['format', 'version', 'model', 'labels', 'audio']);
    assert.equal(data.format, 'xcx-g2s-knn');
    assert.equal(data.version, 2);
    // 画像は version 1 と同じ位置 (トップレベルの model / labels)
    assert.equal(data.model, 'mobilenet_v2_050_224');
    assert.deepEqual(data.labels['りんご'].shape, [3, 8]);
    assert.deepEqual(data.labels['みかん'].shape, [3, 8]);
    assert.equal(data.audio.model, 'speech_commands_18w');
    assert.deepEqual(Object.keys(data.audio.labels), ['ひくい', 'たかい']);
    assert.equal(data.audio.labels['ひくい'].shape[0], 3);
    // ダウンロード用のリンクは画面に残さない
    assert.equal(globalThis.document.body.findAll('a').length, 0);
});

test('保存のダウンロード用 URL は、すぐには無効にせず、1 分後に無効にする', async t => {
    const context = setup();
    await trainImages(context);
    const {blocks} = context;
    const revoked = env.revokedURLs.length;
    t.mock.timers.enable({apis: ['setTimeout']});
    blocks.mlSaveData();
    const {url} = env.downloads[env.downloads.length - 1];
    assert.equal(env.revokedURLs.length, revoked);
    t.mock.timers.tick(59000);
    assert.equal(env.revokedURLs.length, revoked);
    t.mock.timers.tick(1000);
    assert.deepEqual(env.revokedURLs.slice(revoked), [url]);
    t.mock.timers.reset();
});

test('片方だけ学習してあっても保存でき、学習が無いときは何もしない', async () => {
    const context = setup();
    const count = env.downloads.length;
    context.blocks.mlSaveData();
    assert.equal(env.downloads.length, count);
    await trainSounds(context);
    context.blocks.setInputMode({INPUT: 'camera'});
    const data = await save(context.blocks);
    assert.deepEqual(data.labels, {});
    assert.deepEqual(Object.keys(data.audio.labels), ['ひくい', 'たかい']);
});

test('保存した学習データを、別のプロジェクトで読みこんで、すぐ使える', async () => {
    const source = setup();
    await trainImages(source);
    await trainSounds(source);
    source.blocks.setInputMode({INPUT: 'camera'});
    const data = await save(source.blocks);

    const {blocks, runtime} = setup();
    assert.equal(await loadFile(blocks, data), null);
    assert.equal(modalDialogs().length, 0);
    runtime.show(env.image(1));
    await waitForLabel(blocks, 'みかん');
    blocks.setInputMode({INPUT: 'microphone'});
    env.sound = 'low';
    await waitForLabel(blocks, '');
    env.pumpAudio(50);
    await waitForLabel(blocks, 'ひくい');
    blocks.setInputMode({INPUT: 'camera'});
    // 読みこんだものを保存し直すと、同じ中身になる
    assert.deepEqual(await save(blocks), data);
});

test('version 1 の学習データ (画像だけ) も読みこめる', async () => {
    const source = setup();
    await trainImages(source);
    const saved = await save(source.blocks);
    const version1 = {format: saved.format, version: 1, model: saved.model, labels: saved.labels};

    const context = setup();
    await trainSounds(context);
    const {blocks, runtime} = context;
    blocks.setInputMode({INPUT: 'camera'});
    assert.equal(await loadFile(blocks, version1), null);
    runtime.show(env.image(0));
    await waitForLabel(blocks, 'りんご');
    // ファイルに無い側 (音) の学習は消える
    assert.equal(blocks.audioClassifier.hasExamples(), false);
});

test('読みこむと、今の学習と前のラベルは置きかわる', async () => {
    const source = setup();
    await trainImages(source);
    const data = await save(source.blocks);

    const {blocks, runtime} = setup();
    for (let i = 0; i < 3; i++) {
        runtime.show(env.image(0, i * 0.1));
        await blocks.mlTrainLabel({LABEL: 'まえの'});
    }
    await waitForLabel(blocks, 'まえの');
    assert.equal(await loadFile(blocks, data), null);
    assert.equal(blocks.mlLastLabel, '');
    await waitForLabel(blocks, 'りんご');
});

test('読みこみをキャンセルすると、学習はそのまま残る', async () => {
    const context = setup();
    await trainImages(context);
    const {blocks} = context;
    const before = blocks.imageClassifier.exportDataset();
    for (const cancel of [
        dialog => dialog.findAll('button')[0].onclick(),
        dialog => dialog.dispatch('keydown', {code: 'Escape'})
    ]) {
        const loading = blocks.mlLoadData();
        const dialog = modalDialogs().pop();
        // ダイアログが開いている間は、もう 1 つ開かない
        const dialogs = env.dialogs().length;
        await blocks.mlLoadData();
        assert.equal(env.dialogs().length, dialogs);
        cancel(dialog);
        await loading;
        assert.equal(env.dialogs().includes(dialog), false);
        assert.equal(blocks.mlLoadDialogOpened, false);
    }
    assert.deepEqual(blocks.imageClassifier.exportDataset(), before);
});

test('ファイルを選ばずに「読み込む」を押しても、何も起きない', async () => {
    const {blocks} = setup();
    const loading = blocks.mlLoadData();
    const dialog = modalDialogs().pop();
    const [cancelButton, loadButton] = dialog.findAll('button');
    assert.equal(cancelButton.textContent, translations.ja['xcxml.loadDialog.cancel']);
    assert.equal(loadButton.textContent, translations.ja['xcxml.loadDialog.load']);
    loadButton.onclick();
    await env.sleep(5);
    assert.equal(env.dialogs().includes(dialog), true);
    cancelButton.onclick();
    await loading;
});

test('学習データでないファイルは「学習データではありません」と知らせ、学習はそのまま残る', async t => {
    const source = setup();
    await trainImages(source);
    await trainSounds(source);
    source.blocks.setInputMode({INPUT: 'camera'});
    const data = await save(source.blocks);

    const context = setup();
    await trainImages(context);
    await trainSounds(context);
    const {blocks} = context;
    blocks.setInputMode({INPUT: 'camera'});
    const before = await save(blocks);
    t.mock.method(console, 'error', () => {});
    const broken = JSON.parse(JSON.stringify(data));
    broken.audio.labels['ひくい'].data.pop();
    const files = [
        'これは JSON ではありません',
        'null',
        {},
        {format: 'other', model: data.model, labels: data.labels},
        {format: data.format},
        {format: data.format, model: 'other_model', labels: data.labels},
        {format: data.format, model: data.model, labels: {a: {shape: [1, 8]}}},
        {format: data.format, audio: {model: 'other_model', labels: data.audio.labels}},
        // 画像は正しく、音だけ壊れている。画像だけ入れかわってはいけない
        broken
    ];
    for (const file of files) {
        assert.equal(await loadFile(blocks, file), translations.ja['xcxml.loadInvalidFile']);
        assert.deepEqual(await save(blocks), before);
    }
});

test('読みこみの途中でモデルを読めなかったときは、通信の失敗を知らせ、画像も音も元のまま残る', async t => {
    const source = setup();
    for (let i = 0; i < 3; i++) {
        source.runtime.show(env.image(2, i * 0.1));
        await source.blocks.mlTrainLabel({LABEL: 'ぶどう'});
    }
    await trainSounds(source);
    source.blocks.setInputMode({INPUT: 'camera'});
    const data = await save(source.blocks);

    // 画像だけ学習してある (音のモデルは、まだ読みこんでいない)
    const context = setup();
    await trainImages(context);
    const {blocks, runtime} = context;
    const before = await save(blocks);
    t.mock.method(console, 'error', () => {});
    env.offline = true;
    try {
        assert.equal(await loadFile(blocks, data), translations.ja['xcxml.loadFailed']);
    } finally {
        env.offline = false;
    }
    // 画像が新しいもの・音が古いもの、という半端な状態にならない
    assert.deepEqual(await save(blocks), before);
    runtime.show(env.image(0));
    await waitForLabel(blocks, 'りんご');
    // つながれば、同じファイルを読みこめる
    assert.equal(await loadFile(blocks, data), null);
    assert.deepEqual(await save(blocks), data);
    runtime.show(env.image(2));
    await waitForLabel(blocks, 'ぶどう');
});

test('コンテキストが失われても、ラベルの分類が続き、学習データを保存できる', async t => {
    const context = setup();
    await trainImages(context);
    await trainSounds(context);
    const {blocks, runtime} = context;
    blocks.setInputMode({INPUT: 'camera'});
    const before = await save(blocks);
    runtime.show(env.image(0));
    await waitForLabel(blocks, 'りんご');
    t.mock.method(console, 'error', () => {});
    env.loseContext();
    // 失われた直後でも、保存は同じ中身になる
    assert.deepEqual(await save(blocks), before);
    runtime.show(env.image(1));
    await waitForLabel(blocks, 'みかん');
    blocks.setInputMode({INPUT: 'microphone'});
    env.sound = 'high';
    await waitForLabel(blocks, '');
    env.pumpAudio(50);
    await waitForLabel(blocks, 'たかい');
    blocks.setInputMode({INPUT: 'camera'});
    assert.deepEqual(await save(blocks), before);
});

test('エラーダイアログは、同時に 1 つだけ開く', async () => {
    const {blocks} = setup();
    const first = blocks.openErrorDialog('1 つめ');
    assert.equal(await blocks.openErrorDialog('2 つめ'), null);
    assert.equal(env.dialogs().filter(dialog => dialog.modal).length, 1);
    modalDialogs().pop().dispatch('keydown', {code: 'Escape'});
    assert.equal(await first, false);
    assert.equal(blocks.errorDialogOpened, false);
});

test('通知ダイアログは、文言の差しかえ・ゲージ・失敗の表示ができ、重ならない', async t => {
    const {blocks} = setup();
    t.mock.timers.enable({apis: ['setTimeout', 'Date']});
    blocks.openNotice('じゅんび', 3000);
    const first = blocks.notice.dialog;
    blocks.openNotice('ろくおん', 0);
    assert.equal(blocks.notice.dialog, first);
    assert.equal(first.children[0].textContent, 'ろくおん');
    blocks.setNoticeProgress(0.256);
    assert.equal(first.children[1].children[0].style.width, '26%');
    blocks.setNoticeProgress(7);
    assert.equal(first.children[1].children[0].style.width, '100%');
    blocks.closeNotice('しっぱい');
    assert.equal(first.children[0].textContent, 'しっぱい');
    assert.equal(first.children[1].style.display, 'none');
    // 失敗の文言は 5 秒見せる
    t.mock.timers.tick(4999);
    assert.equal(env.dialogs().includes(first), true);
    // 閉じ待ちの間に次の通知を出すと、前のものはすぐ閉じる
    blocks.openNotice('つぎ', 3000);
    assert.equal(env.dialogs().includes(first), false);
    const second = blocks.notice.dialog;
    // 成功のときは、最低表示時間の残りを待ってから閉じる
    t.mock.timers.tick(1000);
    blocks.closeNotice();
    t.mock.timers.tick(1999);
    assert.equal(env.dialogs().includes(second), true);
    t.mock.timers.tick(1);
    assert.equal(env.dialogs().includes(second), false);
    assert.equal(blocks.closingNotice, null);
    t.mock.timers.reset();
});
