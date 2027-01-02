/** @file Check workspace TypeScript with the installed ESLint 8 and TypeScript plugin. */

module.exports = {
    root: true,
    env: { es2022: true, node: true, browser: true, worker: true },
    parser: '@typescript-eslint/parser',
    plugins: ['@typescript-eslint'],
    extends: ['eslint:recommended', 'plugin:@typescript-eslint/recommended'],
    rules: {
        '@typescript-eslint/no-unused-vars': ['error', { argsIgnorePattern: '^_', ignoreRestSiblings: true }],
    },
    ignorePatterns: ['**/dist/', '**/.vite/', '**/coverage/', '**/.venv/'],
};
