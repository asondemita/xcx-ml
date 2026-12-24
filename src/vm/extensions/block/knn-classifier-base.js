/**
 * 特徴抽出モデル + KNN 分類器の共通部分。
 *
 * サブクラスは loadModel() で特徴抽出モデルと KNN 分類器を用意し、
 * 入力に応じた train() / classify() を実装する。
 * 学習データの消去・書き出し・復元はここで共通に扱う。
 *
 * 学習した例は、KNN 分類器 (GPU の上のテンソル) とは別に、CPU 側にも控えを持つ。
 * WebGL のコンテキストが失われると GPU の上のデータは読めなくなるので、
 * そのときはモデルを読み直し、控えから KNN 分類器を作り直す。
 * 書き出し (保存) も控えから行うので、GPU の状態に関係なく保存できる。
 */

import {getBackendGeneration, isBackendLost, reviveBackend} from './ml-assets';

/**
 * KNN 分類時に参照する近傍数
 * @type {number}
 */
export const KNN_K = 3;

/**
 * 学習データの形が正しくないことを表すエラーを作る。
 * 通信の失敗など、ほかの原因のエラーと見分けるために invalidDataset の印を付ける。
 * @param {string} message - エラーの内容
 * @returns {Error} invalidDataset が true のエラー
 */
export const invalidDatasetError = message => Object.assign(new Error(message), {invalidDataset: true});

/**
 * 特徴量を長さ 1 のベクトルにそろえた複製を返す (KNN 分類器が内部で行う正規化と同じ)。
 * @param {Float32Array} values - 特徴量
 * @returns {Float32Array} 正規化した特徴量
 */
const normalize = values => {
    let sum = 0;
    for (let i = 0; i < values.length; i++) {
        sum += values[i] * values[i];
    }
    const norm = Math.sqrt(sum);
    const normalized = new Float32Array(values.length);
    if (norm > 0) {
        for (let i = 0; i < values.length; i++) {
            normalized[i] = values[i] / norm;
        }
    }
    return normalized;
};

export default class KnnClassifierBase {

    /**
     * @param {string} modelId - 特徴抽出に使うモデルの識別子。
     * モデルが変わると特徴量の互換性がなくなるため、学習データに記録して復元時に検査する。
     * @param {string} assetsBaseURL - ライブラリ・モデルの読み込み元 (末尾 / 付き)
     */
    constructor (modelId, assetsBaseURL) {
        /**
         * 特徴抽出モデルの識別子
         * @type {string}
         */
        this.modelId = modelId;

        /**
         * ライブラリ・モデルの読み込み元
         * @type {string}
         */
        this.assetsBaseURL = assetsBaseURL;

        /**
         * ライブラリとモデルのロード処理。一度だけ実行する。
         * @type {?Promise}
         */
        this.loading = null;

        /**
         * ロードが完了しているかどうか
         * @type {boolean}
         */
        this.ready = false;

        /**
         * モデルと学習データを載せたときの、描画コンテキストの世代 (getBackendGeneration)
         * @type {number}
         */
        this.generation = 0;

        /**
         * KNN 分類器
         */
        this.knn = null;

        /**
         * 学習した例の控え (CPU 側)。ラベルごとに、正規化ずみの特徴量を 1 例ずつ持つ。
         * @type {Map<string, {size: number, rows: Array<Float32Array>}>}
         */
        this.examples = new Map();
    }

    /**
     * 載せてあるモデルと KNN 分類器が、もう使えなくなっているかどうか。
     * @returns {boolean} 描画コンテキストが失われた (または作り直された) あとなら true
     */
    isStale () {
        return this.ready && (isBackendLost() || this.generation !== getBackendGeneration());
    }

    /**
     * ライブラリとモデルをロードする (未ロードのときだけ)。
     * 描画コンテキストが失われていたときは、モデルを読み直し、学習データを控えから載せ直す。
     * @returns {Promise} 準備完了で resolve する Promise
     */
    load () {
        if (this.isStale()) {
            this.loading = null;
            this.ready = false;
            this.knn = null;
        }
        if (!this.loading) {
            let generation = 0;
            this.loading = reviveBackend()
                .then(() => {
                    generation = getBackendGeneration();
                    return this.loadModel();
                })
                .then(() => {
                    this.generation = generation;
                    this.rebuildKnn();
                    this.ready = true;
                })
                .catch(error => {
                    // 失敗したら次回の呼び出しでリトライできるようにする
                    this.loading = null;
                    throw error;
                });
        }
        return this.loading;
    }

    /**
     * 特徴抽出モデルと KNN 分類器を用意する。サブクラスで実装する。
     * @returns {Promise} 準備完了で resolve する Promise
     */
    loadModel () {
        return Promise.reject(new Error('loadModel() is not implemented'));
    }

    /**
     * ライブラリとモデルのロードが完了しているかどうか。
     * @returns {boolean} 準備完了なら true
     */
    isReady () {
        return this.ready;
    }

    /**
     * 学習済みの例があるかどうか。
     * @returns {boolean} 1 つ以上のラベルが学習済みなら true
     */
    hasExamples () {
        return this.examples.size > 0;
    }

    /**
     * 控えの内容で KNN 分類器の学習データを置きかえる。
     */
    rebuildKnn () {
        if (!this.knn) return;
        this.knn.clearAllClasses();
        if (this.examples.size === 0) return;
        const dataset = {};
        for (const [label, {size, rows}] of this.examples) {
            const data = new Float32Array(rows.length * size);
            rows.forEach((row, i) => data.set(row, i * size));
            dataset[label] = window.tf.tensor2d(data, [rows.length, size]);
        }
        this.knn.setClassifierDataset(dataset);
    }

    /**
     * 特徴量を指定ラベルの例として追加する。渡したテンソルはここで破棄する。
     * @param {Tensor} features - 特徴量テンソル
     * @param {string} label - ラベル
     */
    addExample (features, label) {
        try {
            const values = features.dataSync();
            if (isBackendLost()) {
                // 読み出した値は当てにならないので、学習しない
                throw new Error('graphics context is lost');
            }
            // addExample は内部でコピーを保持するので、渡したテンソルはすぐ破棄してよい
            this.knn.addExample(features, label);
            let examples = this.examples.get(label);
            if (!examples) {
                examples = {size: values.length, rows: []};
                this.examples.set(label, examples);
            }
            examples.rows.push(normalize(values));
        } finally {
            features.dispose();
        }
    }

    /**
     * 特徴量を分類してラベルを返す。渡したテンソルはここで破棄する。
     * @param {Tensor} features - 特徴量テンソル
     * @returns {Promise<string>} 分類されたラベル
     */
    async predictLabel (features) {
        try {
            const result = await this.knn.predictClass(features, KNN_K);
            if (isBackendLost()) {
                // 読み出した結果は当てにならない。次の呼び出しで作り直す
                throw new Error('graphics context is lost');
            }
            return result.label;
        } finally {
            features.dispose();
        }
    }

    /**
     * 学習した例をすべて消去する。保持していたテンソルも解放される。
     */
    reset () {
        this.setExamples(new Map());
    }

    /**
     * 学習データを JSON 化できる形で書き出す。CPU 側の控えから作る。
     * @returns {{model: string, labels: object}} 学習データ
     */
    exportDataset () {
        const labels = {};
        for (const [label, {size, rows}] of this.examples) {
            const data = [];
            for (const row of rows) {
                for (let i = 0; i < size; i++) {
                    data.push(row[i]);
                }
            }
            labels[label] = {
                shape: [rows.length, size],
                data: data
            };
        }
        return {
            model: this.modelId,
            labels: labels
        };
    }

    /**
     * 学習データがこの分類器で復元できる形かを検査し、控えと同じ形に直す。
     * 今の学習内容には触らない。
     * @param {object} data - exportDataset() 形式の学習データ
     * @returns {Map<string, {size: number, rows: Array<Float32Array>}>} 学習した例
     * @throws {Error} 復元できない形のとき (invalidDataset が true)
     */
    decodeDataset (data) {
        if (!data || typeof data.labels !== 'object' || data.labels === null) {
            throw invalidDatasetError('invalid learning data format');
        }
        const decoded = new Map();
        const labels = Object.keys(data.labels);
        if (labels.length === 0) return decoded;
        if (data.model !== this.modelId) {
            // 別のモデルで作った特徴量は互換性がない
            throw invalidDatasetError(`incompatible model: ${data.model}`);
        }
        let featureSize = 0;
        for (const label of labels) {
            const examples = data.labels[label];
            if (!examples || !Array.isArray(examples.shape) || !Array.isArray(examples.data)) {
                throw invalidDatasetError(`invalid examples for label: ${label}`);
            }
            const [count, size] = examples.shape;
            if (examples.shape.length !== 2 ||
                !Number.isInteger(count) || !Number.isInteger(size) || count < 1 || size < 1 ||
                examples.data.length !== count * size ||
                !examples.data.every(value => typeof value === 'number')) {
                throw invalidDatasetError(`invalid shape of examples for label: ${label}`);
            }
            if (featureSize === 0) featureSize = size;
            if (size !== featureSize) {
                throw invalidDatasetError(`inconsistent size of examples for label: ${label}`);
            }
            const values = Float32Array.from(examples.data);
            const rows = [];
            for (let i = 0; i < count; i++) {
                rows.push(values.subarray(i * size, (i + 1) * size));
            }
            decoded.set(label, {size, rows});
        }
        return decoded;
    }

    /**
     * 学習データを載せるのに必要な準備 (ライブラリとモデルのロード) をすませる。
     * 例が 1 つも無いときはロードしない。今の学習内容には触らない。
     * @param {Map} examples - decodeDataset() が返した学習した例
     * @returns {Promise} 準備完了で resolve する Promise
     */
    async prepareFor (examples) {
        if (examples.size > 0) await this.load();
    }

    /**
     * 学習した例を置きかえる。今の学習内容は破棄される。
     * 通信などの待ちが無いので、途中で失敗して半端な状態で残ることがない。
     * @param {Map} examples - decodeDataset() が返した学習した例
     */
    setExamples (examples) {
        this.examples = examples;
        // モデルが使えなくなっているときは、次の load() が控えから作り直す
        if (this.ready && !this.isStale()) this.rebuildKnn();
    }

    /**
     * 書き出した学習データを復元する。今の学習内容は破棄される。
     * 例が 1 つも無いデータのときはモデルをロードせず、学習内容の消去だけ行う。
     * 形が正しくないときやロードに失敗したときは、今の学習内容をそのまま残す。
     * @param {object} data - exportDataset() 形式の学習データ
     * @returns {Promise} 復元完了で resolve する Promise
     */
    async importDataset (data) {
        const examples = this.decodeDataset(data);
        await this.prepareFor(examples);
        this.setExamples(examples);
    }
}
