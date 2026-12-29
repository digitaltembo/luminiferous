/** `npm run release -- patch|minor|major|x.y.z`: gives every package the new version, commits and tags it. Pushing is left to you. */
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const run = (command: string, ...args: string[]) => execFileSync(command, args, { encoding: 'utf8' }).trim();
const bump = process.argv[2];
if (!/^(patch|minor|major|\d+\.\d+\.\d+(-[\w.]+)?)$/.test(bump ?? '')) throw new Error('Usage: npm run release -- patch|minor|major|x.y.z');
if (run('git', 'status', '--porcelain')) throw new Error('Commit or stash your changes first.');

run('npm', 'version', bump, '--no-git-tag-version');
const { version } = JSON.parse(readFileSync('package.json', 'utf8'));
run('npm', 'version', version, '--no-git-tag-version', '--allow-same-version', '-w', 'packages/build', '-w', 'packages/view', '-w', 'packages/terrain');
run('git', 'commit', '-am', `Release v${version}`);
run('git', 'tag', '-a', `v${version}`, '-m', `v${version}`);
console.log(`Tagged v${version}. Publish it with: git push --follow-tags`);
