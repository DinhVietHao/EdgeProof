import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const registry = 'https://registry.npmjs.org';
const installDirectory = '/opt/pnpm';
const supportedArch = new Set(['x64', 'arm64']);

function integrityFor(packages, name, version) {
  const key = `${name}@${version}`;
  const entries = packages.split(/^  (?=\S)/m);
  const matches = entries.filter((entry) => {
    const heading = entry.split('\n', 1)[0];
    return heading === `${key}:` || heading === `'${key}':` || heading === `"${key}":`;
  });
  if (matches.length !== 1) {
    throw new Error(`Expected one lockfile package entry for ${key}, found ${matches.length}`);
  }
  const resolutions = [...matches[0].matchAll(/^ {4}resolution:[ \t]*(.*)$/gm)];
  const integrity = resolutions.length === 1 &&
    /^\{integrity: (sha512-[A-Za-z0-9+/]{86}==)\}$/.exec(resolutions[0][1]);
  if (!integrity) {
    throw new Error(`Expected one SHA-512 integrity in the lockfile for ${key}`);
  }
  return integrity[1];
}

// Security invariant: verify each archive's SHA-512 before writing, extracting or executing it.
async function downloadVerifiedArchive(name, version, integrity, output) {
  const basename = name.split('/').at(-1);
  const url = `${registry}/${name}/-/${basename}-${version}.tgz`;
  const response = await fetch(url, { redirect: 'error' });
  if (!response.ok) {
    throw new Error(`Download failed for ${name}@${version}: HTTP ${response.status}`);
  }
  const archive = Buffer.from(await response.arrayBuffer());
  const actual = `sha512-${createHash('sha512').update(archive).digest('base64')}`;
  if (actual !== integrity) {
    throw new Error(`SHA-512 mismatch for ${name}@${version}: expected ${integrity}, got ${actual}`);
  }
  await writeFile(output, archive);
  console.log(`Verified SHA-512 for ${name}@${version}`);
}

async function bootstrap() {
  if (process.platform !== 'linux' || !supportedArch.has(process.arch)) {
    throw new Error(`Unsupported pnpm bootstrap platform: ${process.platform}/${process.arch}`);
  }
  const manifest = JSON.parse(await readFile('package.json', 'utf8'));
  const pin = typeof manifest.packageManager === 'string' &&
    /^pnpm@(\d+\.\d+\.\d+)$/.exec(manifest.packageManager);
  if (!pin) {
    throw new Error('package.json must pin an exact pnpm version in packageManager');
  }
  const version = pin[1];
  const nativeName = `@pnpm/exe.linux-${process.arch}`;
  const lock = await readFile('pnpm-lock.yaml', 'utf8');
  // pnpm v12 writes package-manager resolutions in its leading boot document.
  const boot = /^---[ \t]*\n([\s\S]*?)(?=^---[ \t]*$|(?![\s\S]))/m.exec(lock)?.[1];
  const sections = boot?.split(/^packages:[ \t]*\n/m);
  if (sections?.length !== 2) {
    throw new Error('Expected one packages section in the pnpm lockfile boot document');
  }
  const packages = sections[1].split(/^\S/m, 1)[0];
  const nativeIntegrity = integrityFor(packages, nativeName, version);
  const bundleIntegrity = integrityFor(packages, 'pnpm', version);
  const scratch = await mkdtemp(join(tmpdir(), 'pnpm-bootstrap-'));
  try {
    const nativeArchive = join(scratch, 'native.tgz');
    const bundleArchive = join(scratch, 'bundle.tgz');
    await downloadVerifiedArchive(nativeName, version, nativeIntegrity, nativeArchive);
    await downloadVerifiedArchive('pnpm', version, bundleIntegrity, bundleArchive);

    await mkdir(installDirectory, { recursive: true });
    // The native executable looks for the pnpm distribution alongside itself.
    const tarOptions = ['--extract', '--gzip', '--strip-components=1', '-C', installDirectory];
    execFileSync('tar', [...tarOptions, '-f', nativeArchive, 'package/pnpm'], { stdio: 'inherit' });
    execFileSync('tar', [...tarOptions, '-f', bundleArchive, 'package/dist'], { stdio: 'inherit' });
    const installed = execFileSync(join(installDirectory, 'pnpm'), ['--version'], { encoding: 'utf8' });
    if (installed.trim() !== version) {
      throw new Error(`Expected pnpm ${version}, found ${installed.trim()}`);
    }
  } finally {
    await rm(scratch, { recursive: true, force: true });
  }
}

bootstrap().catch((error) => {
  console.error(`pnpm bootstrap: ${error.message}`);
  process.exitCode = 1;
});
