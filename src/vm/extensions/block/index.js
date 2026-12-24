import BlockType from '../../extension-support/block-type';
import ArgumentType from '../../extension-support/argument-type';
import translations from './translations.json';
import blockIcon from './block-icon.png';

import ImageClassifier from './image-classifier';
import AudioClassifier from './audio-classifier';
import {invalidDatasetError} from './knn-classifier-base';
import {assetsBaseURLFrom} from './ml-assets';

/**
 * Formatter which is used for translation.
 * This will be replaced which is used in the runtime.
 * @param {object} messageData - format-message object
 * @returns {string} - message for the locale
 */
let formatMessage = messageData => messageData.defaultMessage;

/**
 * Setup format-message for this extension.
 */
const setupTranslations = () => {
    const localeSetup = formatMessage.setup();
    if (localeSetup && localeSetup.translations[localeSetup.locale]) {
        Object.assign(
            localeSetup.translations[localeSetup.locale],
            translations[localeSetup.locale]
        );
    }
};

const EXTENSION_ID = 'xcxml';

/**
 * URL to get this extension as a module.
 * When it was loaded as a module, 'extensionURL' will be replaced a URL which is retrieved from.
 * @type {string}
 */
let extensionURL = 'https://asondemita.github.io/xcx-ml/dist/xcx-ml.mjs';

/**
 * 学習データファイルのフォーマット識別子
 * @type {string}
 */
const DATA_FORMAT = 'xcx-g2s-knn';

/**
 * 学習データファイルのバージョン。
 * 1: 画像の学習データのみ (model, labels)
 * 2: 1 に音声の学習データ (audio: {model, labels}) を追加。1 の読み手でも画像部分は読める。
 * @type {number}
 */
const DATA_VERSION = 2;

/**
 * 初回セットアップ通知ダイアログの最低表示時間。
 * @type {number} [milliseconds]
 */
const SETUP_NOTICE_MIN_DURATION = 3000;

/**
 * 失敗メッセージの表示時間。
 * @type {number} [milliseconds]
 */
const NOTICE_ERROR_DURATION = 5000;

/**
 * 録音終了メッセージの表示時間。
 * @type {number} [milliseconds]
 */
const NOTICE_DONE_DURATION = 2000;

/**
 * 学習データを保存したあと、ダウンロード用の URL を無効にするまでの時間。
 * クリックの直後に無効にすると、ダウンロードが始まる前に URL が使えなくなるブラウザがある。
 * @type {number} [milliseconds]
 */
const DOWNLOAD_URL_LIFETIME = 60000;

/**
 * 学習・分類の入力元。
 * @readonly
 * @enum {string}
 */
const InputMode = {
    /** カメラ画像 */
    CAMERA: 'camera',

    /** マイクの音 */
    MICROPHONE: 'microphone'
};

/**
 * States the video sensing activity can be set to.
 * @readonly
 * @enum {string}
 */
const VideoState = {
    /** Video turned off. */
    OFF: 'off',

    /** Video turned on with default y axis mirroring. */
    ON: 'on',

    /** Video turned on without default y axis mirroring. */
    ON_FLIPPED: 'on-flipped'
};

/**
 * カメラ画像の分類で、ラベルを切り替えるのに必要な「同じ結果が続いた回数」。
 * 分類は約 0.2 秒ごとなので、3 回で約 0.6 秒。
 * @type {number}
 */
const ML_STABLE_COUNT = 3;

/**
 * 最後の分類からこの時間が過ぎていたら、連続して分類していなかったとみなす。
 * @type {number} [milliseconds]
 */
const ML_STABLE_STALE_TIME = 1000;

/**
 * ラベルが確定するまで分類を繰り返す最大回数。
 * @type {number}
 */
const ML_STABLE_MAX_TRIES = 10;

/**
 * Scratch 3.0 blocks for machine learning (KNN image / sound classification).
 */
class ExtensionBlocks {

    /**
     * A translation object which is used in this class.
     * @param {FormatObject} formatter - translation object
     */
    static set formatMessage (formatter) {
        formatMessage = formatter;
        if (formatMessage) setupTranslations();
    }

    /**
     * @return {string} - the name of this extension.
     */
    static get EXTENSION_NAME () {
        return formatMessage({
            id: 'xcxml.name',
            default: 'Machine Learning',
            description: 'name of the extension'
        });
    }

    /**
     * @return {string} - the ID of this extension.
     */
    static get EXTENSION_ID () {
        return EXTENSION_ID;
    }

    /**
     * URL to get this extension.
     * @type {string}
     */
    static get extensionURL () {
        return extensionURL;
    }

    /**
     * Set URL to get this extension.
     * The extensionURL will be changed to the URL of the loading server.
     * @param {string} url - URL
     */
    static set extensionURL (url) {
        extensionURL = url;
    }

    /**
     * Construct a set of blocks for machine learning.
     * @param {Runtime} runtime - the Scratch 3.0 runtime.
     */
    constructor (runtime) {
        /**
         * The Scratch 3.0 runtime.
         * @type {Runtime}
         */
        this.runtime = runtime;

        if (runtime.formatMessage) {
            // Replace 'formatMessage' to a formatter which is used in the runtime.
            formatMessage = runtime.formatMessage;
        }

        /**
         * 画像分類器 (MobileNet + KNN)。ML ブロックが最初に使われたときに生成する。
         * @type {?ImageClassifier}
         */
        this.imageClassifier = null;

        /**
         * 音声分類器 (speech-commands + KNN)。マイクモードで最初に使われたときに生成する。
         * @type {?AudioClassifier}
         */
        this.audioClassifier = null;

        /**
         * 学習・分類の入力元。既存プロジェクトとの互換性のため初期値はカメラ。
         * @type {InputMode}
         */
        this.inputMode = InputMode.CAMERA;

        /**
         * 実行中の分類処理。モニターなどからの連続呼び出しを 1 つにまとめる。
         * @type {?Promise<string>}
         */
        this.mlClassifyRequest = null;

        /**
         * 最後に分類されたラベル。
         * @type {string}
         */
        this.mlLastLabel = '';

        /**
         * 確定待ちの分類結果 (同じ結果が続いたらラベルになる)。
         * @type {?string}
         */
        this.mlCandidateLabel = null;

        /**
         * 確定待ちの分類結果が連続した回数。
         * @type {number}
         */
        this.mlCandidateCount = 0;

        /**
         * 最後に分類した時刻。
         * @type {number} [milliseconds]
         */
        this.mlLabelUpdatedTime = 0;

        /**
         * 分類結果のキャッシュ有効時間。
         * @type {number} [milliseconds]
         */
        this.mlLabelUpdateIntervalTime = 200;

        /**
         * 「ビデオを切にする」ブロックでカメラを切ってあるかどうか。
         * 切ってある間は、ラベルの分類のためにカメラを入れ直さない。
         * @type {boolean}
         */
        this.videoOff = false;

        /**
         * 学習データ読み込みダイアログが開いているかどうか。
         * @type {boolean}
         */
        this.mlLoadDialogOpened = false;

        /**
         * エラーダイアログが開いているかどうか。
         * @type {boolean}
         */
        this.errorDialogOpened = false;

        /**
         * 表示中の通知ダイアログ (セットアップ中・録音中など)。
         * @type {?{dialog: HTMLDialogElement, label: HTMLElement, gauge: HTMLElement, gaugeFill: HTMLElement,
         *   openedAt: number, minDuration: number}}
         */
        this.notice = null;

        /**
         * 閉じる予定で表示中の通知ダイアログ (closeNotice 後の待ち時間中)。
         * @type {?{dialog: HTMLDialogElement, timer: number}}
         */
        this.closingNotice = null;
    }

    /**
     * 画像分類器を返す。まだ無ければ生成する。
     * ライブラリ・モデルは、この拡張機能本体が読み込まれた URL と同じ場所から読む。
     * @returns {ImageClassifier} 画像分類器
     */
    getImageClassifier () {
        if (!this.imageClassifier) {
            this.imageClassifier = new ImageClassifier(assetsBaseURLFrom(ExtensionBlocks.extensionURL));
        }
        return this.imageClassifier;
    }

    /**
     * 音声分類器を返す。まだ無ければ生成する。
     * ライブラリ・モデルは、この拡張機能本体が読み込まれた URL と同じ場所から読む。
     * @returns {AudioClassifier} 音声分類器
     */
    getAudioClassifier () {
        if (!this.audioClassifier) {
            this.audioClassifier = new AudioClassifier(assetsBaseURLFrom(ExtensionBlocks.extensionURL));
        }
        return this.audioClassifier;
    }

    /**
     * 今の入力モードに対応する分類器を返す (未生成なら null)。
     * @returns {?ImageClassifier|AudioClassifier} 分類器
     */
    getCurrentClassifier () {
        return this.inputMode === InputMode.MICROPHONE ? this.audioClassifier : this.imageClassifier;
    }

    /**
     * 分類結果のキャッシュを捨てる。
     */
    clearLabelCache () {
        this.mlLastLabel = '';
        this.mlLabelUpdatedTime = 0;
        this.mlCandidateLabel = null;
        this.mlCandidateCount = 0;
    }

    /**
     * ビデオ入力を有効にして、フレームが取得できる状態の video 要素を返す。
     * @returns {Promise<HTMLVideoElement>} ビデオ要素で resolve する Promise
     */
    async getVideoInput () {
        const video = this.runtime.ioDevices.video;
        await video.enableVideo();
        const input = video.provider ? video.provider.video : null;
        if (!input) {
            throw new Error('video input is not available');
        }
        // カメラ起動直後はフレームがまだ無いことがあるので待つ (最大 10 秒)
        for (let i = 0; input.readyState < 2; i++) {
            if (i >= 100) throw new Error('timeout to wait video input ready');
            await new Promise(resolve => setTimeout(resolve, 100));
        }
        return input;
    }

    /**
     * 処理中であることを知らせる非モーダルのダイアログを表示する。
     * 閉じるのは closeNotice()。すでに表示中なら文言だけ差し替える。
     * @param {string} message - 表示する文言
     * @param {number} minDuration - 最低表示時間 [milliseconds]
     */
    openNotice (message, minDuration) {
        if (this.notice) {
            this.updateNotice(message, minDuration);
            return;
        }
        if (this.closingNotice) {
            // 前のダイアログが閉じ待ちなら、重ならないようにすぐ閉じる
            clearTimeout(this.closingNotice.timer);
            this.removeNoticeDialog(this.closingNotice.dialog);
            this.closingNotice = null;
        }
        const dialog = document.createElement('dialog');
        dialog.style.padding = '16px';
        // Scratch GUI の UI より手前に、操作を妨げない非モーダルで出す
        dialog.style.position = 'fixed';
        dialog.style.top = '40%';
        dialog.style.zIndex = '1000';
        const label = document.createElement('div');
        label.textContent = message;
        dialog.appendChild(label);
        // 録音の残り時間を示すゲージ (グレーの帯が左から赤く埋まる)。使うときだけ表示する。
        const gauge = document.createElement('div');
        gauge.style.display = 'none';
        gauge.style.marginTop = '8px';
        gauge.style.height = '10px';
        gauge.style.minWidth = '240px';
        gauge.style.background = '#cccccc';
        gauge.style.borderRadius = '5px';
        gauge.style.overflow = 'hidden';
        const gaugeFill = document.createElement('div');
        gaugeFill.style.width = '0%';
        gaugeFill.style.height = '100%';
        gaugeFill.style.background = '#e53935';
        gaugeFill.style.transition = 'width 60ms linear';
        gauge.appendChild(gaugeFill);
        dialog.appendChild(gauge);
        document.body.appendChild(dialog);
        dialog.show();
        this.notice = {dialog, label, gauge, gaugeFill, openedAt: Date.now(), minDuration};
    }

    /**
     * 通知ダイアログのゲージを表示して進み具合を反映する。
     * @param {number} ratio - 進み具合 (0〜1)
     */
    setNoticeProgress (ratio) {
        const notice = this.notice;
        if (!notice) return;
        notice.gauge.style.display = 'block';
        notice.gaugeFill.style.width = `${Math.round(Math.max(0, Math.min(1, ratio)) * 100)}%`;
    }

    /**
     * 通知ダイアログを DOM から取り除く。
     * @param {HTMLDialogElement} dialog - ダイアログ
     */
    removeNoticeDialog (dialog) {
        if (dialog.open) dialog.close();
        if (dialog.parentNode) dialog.parentNode.removeChild(dialog);
    }

    /**
     * 表示中の通知ダイアログの文言を差し替え、最低表示時間を数え直す。
     * @param {string} message - 表示する文言
     * @param {number} minDuration - 最低表示時間 [milliseconds]
     */
    updateNotice (message, minDuration) {
        const notice = this.notice;
        if (!notice) return;
        notice.label.textContent = message;
        notice.openedAt = Date.now();
        notice.minDuration = minDuration;
    }

    /**
     * 通知ダイアログを閉じる。
     * 成功時は最低表示時間の残りを待ってから閉じる。
     * 失敗時はメッセージを差し替えてしばらく見せてから閉じる。
     * @param {?string} errorMessage - 失敗したときに表示する文言
     */
    closeNotice (errorMessage) {
        const notice = this.notice;
        if (!notice) return;
        this.notice = null;
        let delay = notice.minDuration - (Date.now() - notice.openedAt);
        if (errorMessage) {
            notice.label.textContent = errorMessage;
            notice.gauge.style.display = 'none';
            delay = NOTICE_ERROR_DURATION;
        }
        const closing = {dialog: notice.dialog, timer: 0};
        closing.timer = setTimeout(() => {
            if (this.closingNotice === closing) this.closingNotice = null;
            this.removeNoticeDialog(notice.dialog);
        }, Math.max(0, delay));
        this.closingNotice = closing;
    }

    /**
     * @returns {string} 初回セットアップ中の文言
     */
    get setupNoticeMessage () {
        return formatMessage({
            id: 'xcxml.setupNotice.message',
            default: 'Preparing the machine learning environment. This may take a while...',
            description: 'notice that the first setup takes a while'
        });
    }

    /**
     * 今の入力モードを指定ラベルの例として学習する。
     * @param {string} label - ラベル
     * @returns {Promise} 学習完了で resolve する Promise
     */
    mlTrain (label) {
        if (this.inputMode === InputMode.MICROPHONE) {
            return this.mlTrainAudio(label);
        }
        return this.mlTrainImage(label);
    }

    /**
     * これから約 2 秒間のマイクの音を指定ラベルの例として学習する。
     * 録音中はダイアログに残り時間のゲージを出し、終わると「終了」に変えて 2 秒後に閉じる。
     * 初回はライブラリ・モデルのロードとマイク起動が先に走る。
     * @param {string} label - ラベル
     * @returns {Promise} 学習完了で resolve する Promise
     */
    async mlTrainAudio (label) {
        const classifier = this.getAudioClassifier();
        const firstSetup = !classifier.isReady();
        if (firstSetup) {
            this.openNotice(this.setupNoticeMessage, SETUP_NOTICE_MIN_DURATION);
        }
        try {
            await classifier.prepare();
            this.openNotice(formatMessage({
                id: 'xcxml.listeningNotice.message',
                default: 'Listening to the microphone...',
                description: 'notice that the sound for training is being recorded'
            }), 0);
            this.setNoticeProgress(0);
            await classifier.train(label, ratio => this.setNoticeProgress(ratio));
            this.setNoticeProgress(1);
            this.updateNotice(formatMessage({
                id: 'xcxml.listeningNotice.done',
                default: 'Done',
                description: 'notice that the recording for training has finished'
            }), NOTICE_DONE_DURATION);
            this.closeNotice();
        } catch (error) {
            this.closeNotice(formatMessage({
                id: 'xcxml.setupNotice.failedMicrophone',
                default: 'Setup failed. Check the network connection and the microphone, then click the block again.',
                description: 'message when the first setup with microphone failed'
            }));
            console.error(error);
        }
    }

    /**
     * 現在のカメラ画像を指定ラベルの例として学習する。
     * 初回はライブラリ・モデルのロードとカメラ起動が走るため、通知ダイアログを表示する。
     * @param {string} label - ラベル
     * @returns {Promise} 学習完了で resolve する Promise
     */
    async mlTrainImage (label) {
        const classifier = this.getImageClassifier();
        const firstSetup = !classifier.isReady();
        if (firstSetup) {
            this.openNotice(this.setupNoticeMessage, SETUP_NOTICE_MIN_DURATION);
        }
        try {
            // 学習はユーザーがその場で頼んだ操作なので、カメラを切ってあっても入れ直す
            this.videoOff = false;
            const input = await this.getVideoInput();
            await classifier.train(input, label);
            if (firstSetup) {
                this.closeNotice();
            }
        } catch (error) {
            if (firstSetup) {
                this.closeNotice(formatMessage({
                    id: 'xcxml.setupNotice.failed',
                    default: 'Setup failed. Check the network connection and the camera, then click the block again.',
                    description: 'message when the first setup failed'
                }));
            }
            console.error(error);
        }
    }

    /**
     * ラベル1を学習する。
     * @returns {Promise} 学習完了で resolve する Promise
     */
    mlTrainLabel1 () {
        return this.mlTrain('1');
    }

    /**
     * ラベル2を学習する。
     * @returns {Promise} 学習完了で resolve する Promise
     */
    mlTrainLabel2 () {
        return this.mlTrain('2');
    }

    /**
     * ラベル3を学習する。
     * @returns {Promise} 学習完了で resolve する Promise
     */
    mlTrainLabel3 () {
        return this.mlTrain('3');
    }

    /**
     * 指定した名前のラベルを学習する。
     * ラベル名が空のときは何もしない。
     * @param {object} args - ブロックの引数
     * @param {string} args.LABEL - ラベル名
     * @returns {?Promise} 学習完了で resolve する Promise
     */
    mlTrainLabel (args) {
        const label = String(args.LABEL).trim();
        if (label === '') return null;
        return this.mlTrain(label);
    }

    /**
     * 1 回分の分類結果を受け取り、同じ結果が必要な回数だけ続いたらラベルとして確定する。
     * @param {string} label - 今回の分類結果
     * @param {number} requiredCount - 確定に必要な連続回数
     * @returns {boolean} 今回の結果がラベルとして確定していれば true
     */
    updateLabel (label, requiredCount) {
        if (label === this.mlCandidateLabel) {
            this.mlCandidateCount++;
        } else {
            this.mlCandidateLabel = label;
            this.mlCandidateCount = 1;
        }
        this.mlLabelUpdatedTime = Date.now();
        if (this.mlCandidateCount < requiredCount) return false;
        this.mlLastLabel = label;
        return true;
    }

    /**
     * 同じ結果が続いてラベルが確定するまで、分類を繰り返す。
     * 最大回数まで繰り返しても確定しないときは、最後の分類結果をラベルにする。
     * @param {function(): Promise<boolean>} classifyOnce - 1 回分類し、確定したら true で resolve する関数
     * @returns {Promise} 確定したら resolve する Promise
     */
    async classifyUntilStable (classifyOnce) {
        this.mlCandidateLabel = null;
        this.mlCandidateCount = 0;
        for (let i = 0; i < ML_STABLE_MAX_TRIES; i++) {
            // 繰り返しの途中でカメラを切られたら、入れ直さずにやめる
            if (this.isVideoOff()) return;
            if (await classifyOnce()) return;
            await new Promise(resolve => setTimeout(resolve, this.mlLabelUpdateIntervalTime));
        }
        if (this.isVideoOff()) return;
        if (this.mlCandidateLabel !== null) this.mlLastLabel = this.mlCandidateLabel;
    }

    /**
     * カメラ入力で、「ビデオを切にする」ブロックによってカメラを切ってあるかどうか。
     * @returns {boolean} 切ってあれば true
     */
    isVideoOff () {
        return this.videoOff && this.inputMode !== InputMode.MICROPHONE;
    }

    /**
     * 今の入力 (カメラ画像またはマイクの音) を分類してラベルを返す。
     * 未学習のときはカメラ・マイクを起動せずに空文字列を返す。
     * 「ビデオを切にする」でカメラを切ってある間も、カメラを入れ直さずに空文字列を返す。
     * 短時間に連続で呼ばれた場合 (ステージのモニターなど) はキャッシュを返し、
     * 推論が過剰に走らないようにする。
     * カメラ画像のときは、物を置く途中の手などに反応しないように、
     * 同じ分類結果が ML_STABLE_COUNT 回続いてからラベルを切り替える。
     * @returns {string|Promise<string>} 分類されたラベル
     */
    mlLabel () {
        const classifier = this.getCurrentClassifier();
        if (!classifier || !classifier.hasExamples()) return '';
        if (this.isVideoOff()) return '';
        const elapsed = Date.now() - this.mlLabelUpdatedTime;
        if (elapsed < this.mlLabelUpdateIntervalTime) {
            return this.mlLastLabel;
        }
        if (!this.mlClassifyRequest) {
            const isAudio = this.inputMode === InputMode.MICROPHONE;
            const classifyOnce = () => (isAudio ?
                classifier.classify() :
                this.getVideoInput().then(input => classifier.classify(input))
            ).then(label => this.updateLabel(label, isAudio ? 1 : ML_STABLE_COUNT));
            // しばらく分類していなかったときは、前のラベルを捨てる。
            // 残しておくと、結果を待たずに比べるハットブロックが、もう映っていない物のラベルで始まってしまう
            const stale = elapsed > ML_STABLE_STALE_TIME;
            if (stale) this.mlLastLabel = '';
            // カメラ画像では (たまにしか呼ばれないスクリプトなど)、
            // 1 回の呼び出しの中で確定するまで分類を繰り返して、古いラベルを返さないようにする
            const classifying = (!isAudio && stale) ?
                this.classifyUntilStable(classifyOnce) :
                classifyOnce();
            this.mlClassifyRequest = classifying
                .catch(error => {
                    console.error(error);
                })
                .then(() => this.mlLastLabel)
                .finally(() => {
                    this.mlClassifyRequest = null;
                });
        }
        return this.mlClassifyRequest;
    }

    /**
     * 分類結果が指定したラベルになったときに開始するハットブロック。
     * ランタイムから毎フレーム呼ばれるので、ここで分類を進めておき (結果は待たない)、
     * 最後に分類されたラベルと比べる。エッジ検出はランタイムが行う。
     * @param {object} args - ブロックの引数
     * @param {string} args.LABEL - ラベル名
     * @returns {boolean} 最後に分類されたラベルが指定したラベルなら true
     */
    mlWhenLabelReceived (args) {
        const label = String(args.LABEL).trim();
        if (label === '') return false;
        if (this.isVideoOff()) return false;
        this.mlLabel();
        return this.mlLastLabel === label;
    }

    /**
     * 学習した内容 (画像・音声の両方) をすべてリセットする。
     */
    mlReset () {
        if (this.imageClassifier) {
            this.imageClassifier.reset();
        }
        if (this.audioClassifier) {
            this.audioClassifier.reset();
        }
        this.clearLabelCache();
    }

    /**
     * 学習データ (画像・音声の両方) を JSON ファイルとして保存 (ダウンロード) する。
     */
    mlSaveData () {
        const imageTrained = this.imageClassifier && this.imageClassifier.hasExamples();
        const audioTrained = this.audioClassifier && this.audioClassifier.hasExamples();
        if (!imageTrained && !audioTrained) {
            // 学習データが無いときは何もしない
            return;
        }
        // 画像のデータはバージョン 1 と同じ位置 (model, labels) に置き、古い読み手との互換性を保つ
        const json = JSON.stringify(Object.assign(
            {
                format: DATA_FORMAT,
                version: DATA_VERSION
            },
            this.getImageClassifier().exportDataset(),
            {
                audio: this.getAudioClassifier().exportDataset()
            }
        ));
        const blob = new Blob([json], {type: 'application/json'});
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement('a');
        anchor.href = url;
        anchor.download = `xcx-ml-${Date.now()}.json`;
        document.body.appendChild(anchor);
        anchor.click();
        document.body.removeChild(anchor);
        setTimeout(() => URL.revokeObjectURL(url), DOWNLOAD_URL_LIFETIME);
    }

    /**
     * ファイル選択ダイアログを開いて学習データを読み込む。
     * 今の学習内容は読み込んだ内容で置き換えられる。
     * @returns {Promise} 読み込み完了またはキャンセルで resolve する Promise
     */
    async mlLoadData () {
        if (this.mlLoadDialogOpened) {
            // prevent to open multiple dialogs
            return;
        }
        this.mlLoadDialogOpened = true;
        const inputDialog = document.createElement('dialog');
        inputDialog.style.padding = '0px';
        const dialogFace = document.createElement('div');
        dialogFace.style.padding = '16px';
        inputDialog.appendChild(dialogFace);
        const label = document.createTextNode(formatMessage({
            id: 'xcxml.loadDialog.message',
            default: 'select a learning data file',
            description: 'label of learning data loading dialog'
        }));
        dialogFace.appendChild(label);
        // File input
        const fileForm = document.createElement('form');
        fileForm.setAttribute('method', 'dialog');
        fileForm.style.margin = '8px';
        fileForm.addEventListener('submit', e => {
            e.preventDefault();
        });
        dialogFace.appendChild(fileForm);
        const fileInput = document.createElement('input');
        fileInput.setAttribute('type', 'file');
        fileInput.setAttribute('accept', 'application/json,.json');
        fileForm.appendChild(fileInput);
        // Cancel button
        const cancelButton = document.createElement('button');
        cancelButton.textContent = formatMessage({
            id: 'xcxml.loadDialog.cancel',
            default: 'cancel',
            description: 'cancel button on learning data loading dialog'
        });
        cancelButton.style.margin = '8px';
        dialogFace.appendChild(cancelButton);
        // Load button
        const confirmButton = document.createElement('button');
        confirmButton.textContent = formatMessage({
            id: 'xcxml.loadDialog.load',
            default: 'load',
            description: 'load button on learning data loading dialog'
        });
        confirmButton.style.margin = '8px';
        dialogFace.appendChild(confirmButton);
        const file = await new Promise(resolve => {
            confirmButton.onclick = () => {
                if (fileInput.files.length === 0) return;
                resolve(fileInput.files[0]);
            };
            cancelButton.onclick = () => {
                resolve(null);
            };
            inputDialog.addEventListener('keydown', e => {
                if (e.code === 'Escape') {
                    resolve(null);
                }
            });
            document.body.appendChild(inputDialog);
            inputDialog.showModal();
        })
            .finally(() => {
                document.body.removeChild(inputDialog);
                this.mlLoadDialogOpened = false;
            });
        if (!file) return;
        try {
            let parsed = null;
            try {
                parsed = JSON.parse(await file.text());
            } catch (error) {
                throw invalidDatasetError(`not a JSON file: ${error.message}`);
            }
            await this.restoreLearningData(parsed);
            this.clearLabelCache();
        } catch (error) {
            console.error(error);
            // ファイルの中身が違うのか、モデルの読みこみ (通信) に失敗したのかを分けて知らせる
            this.openErrorDialog(error.invalidDataset ?
                formatMessage({
                    id: 'xcxml.loadInvalidFile',
                    default: 'This file is not learning data for this extension.',
                    description: 'error message for invalid learning data file'
                }) :
                formatMessage({
                    id: 'xcxml.loadFailed',
                    default: 'Failed to load the learning data. ' +
                        'Check the network connection, then click the block again.',
                    description: 'error message when the model for the learning data could not be loaded'
                }));
        }
    }

    /**
     * 学習データファイルの内容を画像・音声の分類器に復元する。
     * ファイルに含まれない側の学習内容は消去する。
     * 途中で失敗したときは、画像・音声のどちらの学習内容も元のまま残す。
     * @param {object} parsed - JSON.parse 済みの学習データ
     * @returns {Promise} 復元完了で resolve する Promise
     */
    async restoreLearningData (parsed) {
        if (!parsed || parsed.format !== DATA_FORMAT || (!parsed.labels && !parsed.audio)) {
            throw invalidDatasetError('invalid learning data format');
        }
        const imageData = {model: parsed.model, labels: parsed.labels || {}};
        const audioData = parsed.audio || {labels: {}};
        const imageClassifier = this.getImageClassifier();
        const audioClassifier = this.getAudioClassifier();
        // 片方だけ復元されて中途半端にならないよう、検査とモデルのロード (通信が要る) を
        // 両方ともすませてから、まとめて入れかえる
        const imageExamples = imageClassifier.decodeDataset(imageData);
        const audioExamples = audioClassifier.decodeDataset(audioData);
        await imageClassifier.prepareFor(imageExamples);
        await audioClassifier.prepareFor(audioExamples);
        imageClassifier.setExamples(imageExamples);
        audioClassifier.setExamples(audioExamples);
    }

    /**
     * 学習・分類の入力元を切り替える。
     * マイクから切り替えたときはマイクを停止する。カメラの表示はビデオブロックに任せる。
     * @param {object} args - the block's arguments.
     * @param {string} args.INPUT - 入力元 (InputMode)
     */
    setInputMode (args) {
        const mode = args.INPUT === InputMode.MICROPHONE ? InputMode.MICROPHONE : InputMode.CAMERA;
        if (mode === this.inputMode) return;
        this.inputMode = mode;
        this.clearLabelCache();
        if (mode !== InputMode.MICROPHONE && this.audioClassifier) {
            this.audioClassifier.stopMicrophone();
        }
    }

    /**
     * A scratch command block handle that configures the video state from
     * passed arguments.
     * @param {object} args - the block arguments
     * @param {VideoState} args.VIDEO_STATE - the video state to set the device to
     */
    videoToggle (args) {
        const state = args.VIDEO_STATE;
        if (state === VideoState.OFF) {
            this.videoOff = true;
            this.clearLabelCache();
            this.runtime.ioDevices.video.disableVideo();
        } else {
            if (this.videoOff) {
                // 切る前のラベルが残らないように、入れ直したら分類をやり直す
                this.videoOff = false;
                this.clearLabelCache();
            }
            this.runtime.ioDevices.video.enableVideo();
            // Mirror if state is ON. Do not mirror if state is ON_FLIPPED.
            this.runtime.ioDevices.video.mirror = state === VideoState.ON;
        }
    }

    /**
     * エラーメッセージをダイアログで表示する。
     * @param {string} contentHtml - 表示する内容
     * @returns {Promise} ダイアログが閉じられたときに resolve する Promise
     */
    openErrorDialog (contentHtml) {
        if (this.errorDialogOpened) {
            // prevent to open multiple dialogs
            return Promise.resolve(null);
        }
        this.errorDialogOpened = true;
        const errorDialog = document.createElement('dialog');
        errorDialog.style.padding = '0px';
        errorDialog.style.position = 'relative';

        // Close button
        const closeButton = document.createElement('button');
        closeButton.textContent = '✕';
        closeButton.style.position = 'absolute';
        closeButton.style.top = '8px';
        closeButton.style.right = '8px';
        closeButton.style.border = 'none';
        closeButton.style.background = 'none';
        closeButton.style.fontSize = '24px';
        closeButton.style.cursor = 'pointer';
        closeButton.style.outline = 'none';
        closeButton.style.display = 'flex';
        closeButton.style.justifyContent = 'center';
        closeButton.style.alignItems = 'center';
        errorDialog.appendChild(closeButton);

        const dialogFace = document.createElement('div');
        dialogFace.style.padding = '32px';
        dialogFace.innerHTML = contentHtml;
        errorDialog.appendChild(dialogFace);

        return new Promise(resolve => {
            const close = () => {
                resolve(false);
            };
            closeButton.onclick = close;
            errorDialog.addEventListener('keydown', e => {
                if (e.code === 'Escape') {
                    close();
                }
            });

            document.body.appendChild(errorDialog);
            errorDialog.showModal();
            closeButton.focus();
        })
            .finally(() => {
                document.body.removeChild(errorDialog);
                this.errorDialogOpened = false;
            });
    }

    /**
     * @returns {object} metadata for this extension and its blocks.
     */
    getInfo () {
        setupTranslations();
        return {
            id: ExtensionBlocks.EXTENSION_ID,
            name: ExtensionBlocks.EXTENSION_NAME,
            extensionURL: ExtensionBlocks.extensionURL,
            blockIconURI: blockIcon,
            showStatusButton: false,
            blocks: [
                {
                    opcode: 'mlTrainLabel1',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.trainLabel1',
                        default: 'train label 1',
                        description: 'train the current camera image as label 1'
                    })
                },
                {
                    opcode: 'mlTrainLabel2',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.trainLabel2',
                        default: 'train label 2',
                        description: 'train the current camera image as label 2'
                    })
                },
                {
                    opcode: 'mlTrainLabel3',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.trainLabel3',
                        default: 'train label 3',
                        description: 'train the current camera image as label 3'
                    })
                },
                {
                    opcode: 'mlTrainLabel',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.trainLabel',
                        default: 'train label [LABEL]',
                        description: 'train the current camera image as the label of the given name'
                    }),
                    arguments: {
                        LABEL: {
                            type: ArgumentType.STRING,
                            defaultValue: '4'
                        }
                    }
                },
                {
                    opcode: 'mlLabel',
                    blockType: BlockType.REPORTER,
                    disableMonitor: false,
                    text: formatMessage({
                        id: 'xcxml.label',
                        default: 'label',
                        description: 'the label recognized from the current camera image'
                    })
                },
                {
                    opcode: 'mlWhenLabelReceived',
                    blockType: BlockType.HAT,
                    text: formatMessage({
                        id: 'xcxml.whenLabelReceived',
                        default: 'when label [LABEL] received',
                        description: 'start the script when the recognized label becomes the given one'
                    }),
                    arguments: {
                        LABEL: {
                            type: ArgumentType.STRING,
                            defaultValue: '1'
                        }
                    }
                },
                {
                    opcode: 'mlReset',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.reset',
                        default: 'reset learning',
                        description: 'reset all trained examples'
                    })
                },
                {
                    opcode: 'mlSaveData',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.saveData',
                        default: 'save learning data',
                        description: 'save trained examples as a file'
                    })
                },
                {
                    opcode: 'mlLoadData',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.loadData',
                        default: 'load learning data',
                        description: 'load trained examples from a file'
                    })
                },
                '---',
                {
                    opcode: 'setInputMode',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'xcxml.setInput',
                        default: 'set input to [INPUT]',
                        description: 'select camera or microphone as the input for learning and recognition'
                    }),
                    arguments: {
                        INPUT: {
                            type: ArgumentType.STRING,
                            menu: 'INPUT',
                            defaultValue: InputMode.CAMERA
                        }
                    }
                },
                {
                    opcode: 'videoToggle',
                    blockType: BlockType.COMMAND,
                    text: formatMessage({
                        id: 'videoSensing.videoToggle',
                        default: 'turn video [VIDEO_STATE]',
                        description: 'Controls display of the video preview layer'
                    }),
                    arguments: {
                        VIDEO_STATE: {
                            type: ArgumentType.STRING,
                            menu: 'VIDEO_STATE',
                            defaultValue: VideoState.ON
                        }
                    }
                }
            ],
            menus: {
                INPUT: {
                    acceptReporters: true,
                    items: [
                        {
                            text: formatMessage({
                                id: 'xcxml.input.camera',
                                default: 'camera',
                                description: 'camera option of the "set input to [INPUT]" block'
                            }),
                            value: InputMode.CAMERA
                        },
                        {
                            text: formatMessage({
                                id: 'xcxml.input.microphone',
                                default: 'microphone',
                                description: 'microphone option of the "set input to [INPUT]" block'
                            }),
                            value: InputMode.MICROPHONE
                        }
                    ]
                },
                VIDEO_STATE: {
                    acceptReporters: true,
                    items: [
                        {
                            text: formatMessage({
                                id: 'videoSensing.off',
                                default: 'off',
                                description: 'Option for the "turn video [STATE]" block'
                            }),
                            value: VideoState.OFF
                        },
                        {
                            text: formatMessage({
                                id: 'videoSensing.on',
                                default: 'on',
                                description: 'Option for the "turn video [STATE]" block'
                            }),
                            value: VideoState.ON
                        },
                        {
                            text: formatMessage({
                                id: 'videoSensing.onFlipped',
                                default: 'on flipped',
                                description: 'Option for the "turn video [STATE]" block that causes the video to be flipped' +
                                    ' horizontally (reversed as in a mirror)'
                            }),
                            value: VideoState.ON_FLIPPED
                        }
                    ]
                }
            }
        };
    }
}

export {ExtensionBlocks as default, ExtensionBlocks as blockClass};
