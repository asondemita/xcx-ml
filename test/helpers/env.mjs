/**
 * テスト用の実行環境。ブラウザの代わりになる最小限のものを globalThis に置く。
 *
 * - TensorFlow.js と KNN 分類器は、同梱の libs/ の本物を読みこむ (Node では CPU バックエンドで動く)
 * - MobileNet と speech-commands のモデルは重いので、小さな代役に置きかえる
 * - DOM・カメラ・マイク・ダウンロードは、テストから中をのぞける簡単な代役にする
 *
 * 使い方: テストファイルの先頭で `import env from './helpers/env.mjs'` する。
 */
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import vm from 'node:vm';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

/**
 * 画像の代役の特徴量の長さ (本物の MobileNet は 1280)
 */
const IMAGE_FEATURE_SIZE = 8;

const env = {
    /** 拡張機能が読みこまれた URL の代役 */
    extensionURL: 'https://test.invalid/xcx-ml/dist/xcx-ml.mjs',

    /** ライブラリ・モデルの読みこみ元の代役 */
    baseURL: 'https://test.invalid/xcx-ml/',

    /** true の間は、スクリプトとモデルの読みこみがすべて失敗する (ネットが切れた状態) */
    offline: false,

    /** 読みこんだスクリプトの URL */
    loadedScripts: [],

    /** MobileNet を読みこんだときのオプション */
    mobilenetLoads: [],

    /** speech-commands のモデルを読みこんだ URL */
    speechModelLoads: [],

    /** TensorFlow.js のエンジンを初期化した回数 (コンテキスト消失からの復旧) */
    engineResets: 0,

    /** ダウンロードされたファイル */
    downloads: [],

    /** 無効にされたダウンロード用 URL */
    revokedURLs: [],

    /** マイクを許可しないとき true */
    microphoneDenied: false,

    /** マイクに入っている音 ('silence' / 'low' / 'high') */
    sound: 'low',

    /** 作られた AudioContext の代役 */
    audioContexts: [],

    /** 渡したマイクのストリームの代役 */
    streams: [],

    /** WebGL のコンテキストが失われた状態かどうか */
    contextLost: false
};

// ---- DOM の代役 ----

class FakeElement {
    constructor (tagName) {
        this.tagName = tagName.toUpperCase();
        this.style = {};
        this.attributes = {};
        this.children = [];
        this.parentNode = null;
        this.listeners = {};
        this.textContent = '';
        this.innerHTML = '';
        this.open = false;
        this.modal = false;
        this.files = [];
        this.onclick = null;
    }

    appendChild (child) {
        child.parentNode = this;
        this.children.push(child);
        if (this === document.head && child.tagName === 'SCRIPT') {
            queueMicrotask(() => runScript(child));
        }
        return child;
    }

    removeChild (child) {
        const index = this.children.indexOf(child);
        if (index < 0) throw new Error('the node to be removed is not a child of this node');
        this.children.splice(index, 1);
        child.parentNode = null;
        return child;
    }

    setAttribute (name, value) {
        this.attributes[name] = String(value);
    }

    addEventListener (type, listener) {
        (this.listeners[type] = this.listeners[type] || []).push(listener);
    }

    dispatch (type, event = {}) {
        (this.listeners[type] || []).forEach(listener => listener(event));
    }

    show () {
        this.open = true;
    }

    showModal () {
        this.open = true;
        this.modal = true;
    }

    close () {
        this.open = false;
    }

    focus () {}

    click () {
        if (this.tagName === 'A' && this.download) {
            env.downloads.push({name: this.download, url: this.href, blob: blobs.get(this.href)});
        }
        if (this.onclick) this.onclick();
    }

    /**
     * @param {string} tagName - タグ名
     * @returns {Array<FakeElement>} 子孫のうち、タグ名が合う要素
     */
    findAll (tagName) {
        const found = [];
        for (const child of this.children) {
            if (child.tagName === tagName.toUpperCase()) found.push(child);
            if (child.findAll) found.push(...child.findAll(tagName));
        }
        return found;
    }
}

const document = {
    head: new FakeElement('head'),
    body: new FakeElement('body'),
    createElement: tagName => new FakeElement(tagName),
    createTextNode: text => ({nodeType: 3, textContent: text})
};

globalThis.window = globalThis;
globalThis.document = document;

// ---- ダウンロード (Blob の URL) ----

const blobs = new Map();
const originalCreateObjectURL = URL.createObjectURL.bind(URL);
const originalRevokeObjectURL = URL.revokeObjectURL.bind(URL);
URL.createObjectURL = blob => {
    const url = originalCreateObjectURL(blob);
    blobs.set(url, blob);
    return url;
};
URL.revokeObjectURL = url => {
    env.revokedURLs.push(url);
    originalRevokeObjectURL(url);
};

// ---- スクリプトの読みこみ (<script> タグ) ----

/**
 * 画像の特徴抽出の代役。入力の features をそのまま特徴量 ([1, n] のテンソル) にする。
 */
const fakeMobilenet = {
    load: async options => {
        if (env.offline) throw new Error('Failed to fetch');
        env.mobilenetLoads.push(options);
        return {
            infer: input => globalThis.tf.tensor2d([input.features])
        };
    }
};

/**
 * 音の特徴抽出の代役。本物と同じ入力の形 (43 フレーム × 232 ビン) で、隠れ Dense 層を持つ小さなモデル。
 * @returns {object} tf.LayersModel
 */
const makeSpeechModel = () => {
    const tf = globalThis.tf;
    const model = tf.sequential();
    model.add(tf.layers.flatten({inputShape: [43, 232, 1]}));
    model.add(tf.layers.dense({
        units: 6,
        activation: 'tanh',
        kernelInitializer: tf.initializers.randomUniform({minval: -0.01, maxval: 0.01, seed: 7})
    }));
    model.add(tf.layers.dense({units: 3, activation: 'softmax'}));
    return model;
};

/**
 * 読みこんだ TensorFlow.js に、テスト用の差しかえを入れる。
 */
const patchTensorFlow = () => {
    const tf = globalThis.tf;
    // Node には WebGL が無い。初期化の失敗や Node 向けの案内でテストの出力が埋まらないようにする
    tf.removeBackend('webgl');
    tf.env().set('IS_NODE', false);
    tf.loadLayersModel = async url => {
        if (env.offline) throw new Error('Failed to fetch');
        env.speechModelLoads.push(url);
        return makeSpeechModel();
    };
    // WebGL のコンテキスト消失のまね。失われている間は、消失を報告するバックエンドに見せかける
    const originalBackend = tf.backend;
    tf.backend = () => (env.contextLost ?
        {getGPGPUContext: () => ({gl: {isContextLost: () => true}})} :
        originalBackend());
    const engine = tf.engine();
    const originalReset = engine.reset.bind(engine);
    engine.reset = () => {
        env.engineResets++;
        env.contextLost = false;
        originalReset();
        tf.env().set('IS_NODE', false);
    };
};

const runScript = script => {
    const url = script.src;
    if (env.offline || !url.startsWith(env.baseURL)) {
        if (script.onerror) script.onerror(new Error(`cannot load ${url}`));
        return;
    }
    const relativePath = url.slice(env.baseURL.length);
    if (relativePath === 'libs/mobilenet.min.js') {
        globalThis.mobilenet = fakeMobilenet;
    } else {
        const file = path.join(ROOT_DIR, relativePath);
        vm.runInThisContext(readFileSync(file, 'utf8'), {filename: file});
        if (relativePath === 'libs/tf.min.js') patchTensorFlow();
    }
    env.loadedScripts.push(url);
    if (script.onload) script.onload();
};

// ---- マイクの代役 ----

const fillFrequency = data => {
    if (env.sound === 'silence') {
        data.fill(-Infinity);
        return;
    }
    for (let i = 0; i < data.length; i++) {
        const loud = env.sound === 'low' ? i < 100 : i >= 100;
        data[i] = (loud ? -30 : -100) + (i % 7);
    }
};

class FakeAudioContext {
    constructor (options) {
        this.sampleRate = (options && options.sampleRate) || 48000;
        this.state = 'running';
        this.destination = {};
        this.closed = false;
        this.processor = null;
        env.audioContexts.push(this);
    }

    createAnalyser () {
        return {
            fftSize: 0,
            smoothingTimeConstant: 1,
            get frequencyBinCount () {
                return this.fftSize / 2;
            },
            connect () {},
            getFloatFrequencyData: fillFrequency
        };
    }

    createMediaStreamSource () {
        return {connect () {}};
    }

    createScriptProcessor () {
        this.processor = {
            onaudioprocess: null,
            disconnected: false,
            connect () {},
            disconnect () {
                this.disconnected = true;
            }
        };
        return this.processor;
    }

    resume () {
        return Promise.resolve();
    }

    close () {
        this.closed = true;
        return Promise.resolve();
    }
}

globalThis.AudioContext = FakeAudioContext;

Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    writable: true,
    value: {
        mediaDevices: {
            getUserMedia: async () => {
                if (env.microphoneDenied) throw new Error('NotAllowedError');
                const track = {
                    stopped: false,
                    stop () {
                        this.stopped = true;
                    }
                };
                const stream = {track, getTracks: () => [track]};
                env.streams.push(stream);
                return stream;
            }
        }
    }
});

// ---- テストから使う道具 ----

/**
 * @param {number} ms - 待つ時間 [milliseconds]
 * @returns {Promise} 時間がたったら resolve する Promise
 */
env.sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

/**
 * カメラに映すものの代役を作る。番号ごとに、たがいに似ていない特徴量になる。
 * @param {number} index - 絵柄の番号 (0 から IMAGE_FEATURE_SIZE - 1)
 * @param {number} [noise] - 同じ絵柄の中での小さなちがい
 * @returns {{readyState: number, features: Array<number>}} video 要素の代役
 */
env.image = (index, noise = 0) => {
    const features = new Array(IMAGE_FEATURE_SIZE).fill(0.1);
    features[index] = 5 + noise;
    return {readyState: 4, features};
};

/**
 * マイクの音声処理のコールバックを、いちばん新しい AudioContext で指定回数だけ進める。
 * @param {number} count - 進めるフレーム数
 */
env.pumpAudio = count => {
    const context = env.audioContexts[env.audioContexts.length - 1];
    for (let i = 0; i < count; i++) {
        if (context && context.processor && context.processor.onaudioprocess) {
            context.processor.onaudioprocess();
        }
    }
};

/**
 * Promise が終わるまで、マイクのフレームを流し続ける。
 * @param {Promise} promise - 録音を待っている処理
 * @returns {Promise} promise と同じ結果
 */
env.pumpAudioUntil = async promise => {
    let settled = false;
    const watched = promise.finally(() => {
        settled = true;
    });
    watched.catch(() => {});
    while (!settled) {
        env.pumpAudio(8);
        await env.sleep(1);
    }
    return watched;
};

/**
 * WebGL のコンテキストが失われた状態にする。
 * 本物と同じように、それまでのテンソルは TensorFlow.js のエンジンの初期化で使えなくなる。
 */
env.loseContext = () => {
    env.contextLost = true;
};

/**
 * Scratch のランタイムの代役を作る。
 * @param {object} translations - ブロックの translations.json の中身
 * @param {string} [locale] - 表示する言語
 * @returns {object} ランタイムの代役
 */
env.makeRuntime = (translations, locale = 'ja') => {
    const table = {};
    const formatMessage = message => (
        Object.prototype.hasOwnProperty.call(table, message.id) ? table[message.id] : message.default
    );
    formatMessage.setup = () => ({locale, translations: {[locale]: table}});
    const video = {
        enableCount: 0,
        disableCount: 0,
        mirror: false,
        provider: {enabled: false, video: env.image(0)},
        enableVideo () {
            this.enableCount++;
            if (this.provider) this.provider.enabled = true;
            return Promise.resolve();
        },
        disableVideo () {
            this.disableCount++;
            this.provider.enabled = false;
        }
    };
    return {
        formatMessage,
        ioDevices: {video},
        show: image => {
            video.provider.video = image;
        }
    };
};

/**
 * @returns {Array<object>} いま開いているダイアログの代役 (古い順)
 */
env.dialogs = () => document.body.children.filter(child => child.tagName === 'DIALOG');

/**
 * いちばん新しくダウンロードされた学習データを読む。
 * @returns {Promise<object>} JSON.parse した中身
 */
env.lastDownload = async () => JSON.parse(await env.downloads[env.downloads.length - 1].blob.text());

export default env;
