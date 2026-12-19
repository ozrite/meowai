import readline from 'node:readline';
const rl = readline.createInterface({ input: process.stdin });
const send = (obj) => process.stdout.write(JSON.stringify(obj) + '\n');
rl.on('line', (line) => {
  let msg;
  try { msg = JSON.parse(line); } catch { return; }
  if (msg.method === 'initialize') {
    send({ jsonrpc: '2.0', id: msg.id, result: { protocolVersion: '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'meowai-demo-mcp', version: '0.1.0' } } });
  } else if (msg.method === 'notifications/initialized') {
    // notification, no response
  } else if (msg.method === 'tools/list') {
    send({ jsonrpc: '2.0', id: msg.id, result: { tools: [
      { name: 'add_numbers', description: 'Add two numbers and return the sum.', inputSchema: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] } },
    ] } });
  } else if (msg.method === 'tools/call') {
    const args = msg.params?.arguments ?? {};
    if (msg.params?.name === 'add_numbers') {
      const sum = Number(args.a ?? 0) + Number(args.b ?? 0);
      send({ jsonrpc: '2.0', id: msg.id, result: { content: [{ type: 'text', text: `${args.a} + ${args.b} = ${sum}` }], isError: false } });
    } else {
      send({ jsonrpc: '2.0', id: msg.id, result: { content: [{ type: 'text', text: 'Unknown tool' }], isError: true } });
    }
  } else if (msg.id !== undefined) {
    send({ jsonrpc: '2.0', id: msg.id, error: { code: -32601, message: 'Method not found: ' + msg.method } });
  }
});
