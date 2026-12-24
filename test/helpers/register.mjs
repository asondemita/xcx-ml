/**
 * テスト用の読みこみフックを登録する。`node --import ./test/helpers/register.mjs --test …` で使う。
 */
import {register} from 'node:module';

register('./hooks.mjs', import.meta.url);
