// Single persistent simulation. One Float32 xyz buffer per input/output frame.
const fs = require('fs')
const path = require('path')
const sim = require(process.argv[2])
const file = name => path.join(process.argv[3], name)
const {cfg, scene, times} = JSON.parse(fs.readFileSync(file('job.json'), 'utf8'))
function load(name, type) {
  return new type(Uint8Array.from(fs.readFileSync(file(name))).buffer)
}
const rest = load('rest', Float32Array)
const advance = sim(cfg, scene, rest, load('owner', Int32Array),
                    load('free', Float32Array), load('solid', Uint8Array)).advance
const buf = Buffer.alloc(rest.byteLength)
let used = 0, i = 0
process.stdin.on('data', chunk => {
  let offset = 0
  while (offset < chunk.length) {
    const n = chunk.copy(buf, used, offset, offset + buf.length - used)
    used += n
    offset += n
    if (used === buf.length) {
      const result = advance(times[i++], new Float32Array(buf.buffer, buf.byteOffset, rest.length))
      process.stdout.write(Buffer.from(new Uint8Array(result.buffer, result.byteOffset, result.byteLength)))
      used = 0
    }
  }
})
process.stdin.on('end', () => {
  if (used || i !== times.length) throw Error('Incomplete pose stream')
})
