import js from '@eslint/js';
import globals from 'globals';
export default [
  {ignores:['dist/**','node_modules/**','.venv/**']},
  js.configs.recommended,
  {files:['web/*.js'],languageOptions:{ecmaVersion:2022,sourceType:'module',globals:globals.browser}},
  {files:['tests/*.js','eslint.config.js'],languageOptions:{globals:globals.node}},
];
