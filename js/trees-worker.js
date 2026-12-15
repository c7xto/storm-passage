// Builds the tree list off the main thread (about 1.3 s of noise sampling).
import { treeSites } from './world.js';
const a = treeSites();
postMessage(a, [a.buffer]);
