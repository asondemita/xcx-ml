/**
 * 拡張機能のソース (Xcratch のビルド用に書かれた ES モジュール) を、
 * ビルドせずに Node でそのまま読みこむためのフック。
 *
 * - 拡張子を省いた import ('./image-classifier') に .js を補う
 * - scratch-vm の extension-support (ビルド時にシンボリックリンクで入る) を、同じ値の代役に置きかえる
 * - 画像 (.png) と JSON の import を、モジュールとして読めるようにする
 */
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';
import path from 'node:path';

const SRC_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'src') + path.sep;

const STUBS = {
    'extension-support/block-type': `export default {
        BOOLEAN: 'Boolean', BUTTON: 'button', LABEL: 'label', COMMAND: 'command', CONDITIONAL: 'conditional',
        EVENT: 'event', HAT: 'hat', LOOP: 'loop', REPORTER: 'reporter', XML: 'xml'
    };`,
    'extension-support/argument-type': `export default {
        ANGLE: 'angle', BOOLEAN: 'Boolean', COLOR: 'color', NUMBER: 'number', STRING: 'string',
        MATRIX: 'matrix', NOTE: 'note', IMAGE: 'image'
    };`
};

const isSource = url => url.startsWith('file:') && fileURLToPath(url).startsWith(SRC_DIR);

export const resolve = async (specifier, context, nextResolve) => {
    const parentURL = context.parentURL || '';
    if (isSource(parentURL)) {
        for (const name of Object.keys(STUBS)) {
            if (specifier.endsWith(name)) {
                return {url: `xcx-stub:${name}`, shortCircuit: true};
            }
        }
        if (specifier.startsWith('.') && path.extname(specifier) === '') {
            const base = fileURLToPath(new URL(specifier, parentURL));
            for (const extension of ['.js', '.jsx']) {
                if (existsSync(base + extension)) {
                    return {url: pathToFileURL(base + extension).href, shortCircuit: true};
                }
            }
        }
    }
    return nextResolve(specifier, context);
};

export const load = async (url, context, nextLoad) => {
    if (url.startsWith('xcx-stub:')) {
        return {format: 'module', source: STUBS[url.slice('xcx-stub:'.length)], shortCircuit: true};
    }
    if (isSource(url)) {
        const file = fileURLToPath(url);
        if (file.endsWith('.png')) {
            return {
                format: 'module',
                source: `export default ${JSON.stringify(`data:image/png;name=${path.basename(file)}`)};`,
                shortCircuit: true
            };
        }
        const text = await readFile(file, 'utf8');
        if (file.endsWith('.json')) {
            return {format: 'module', source: `export default ${text};`, shortCircuit: true};
        }
        return {format: 'module', source: text, shortCircuit: true};
    }
    return nextLoad(url, context);
};
