"""Drive the Dizher MCP server from a shell: python tests/mcp_call.py OUTDIR CALLS.json  (CALLS.json: [[tool, {args}], ...]; - is stdin)."""
import asyncio
import base64
import json
import os
import sys
from pathlib import Path

from mcp import Client
from mcp.client.stdio import StdioServerParameters


async def main(out, calls):
    out.mkdir(parents=True, exist_ok=True)
    params = StdioServerParameters(command=sys.executable, args=['-m', 'dizher.mcp_server'], env=dict(os.environ))
    failed = 0
    async with Client(params) as client:
        print('tools:', ' '.join(t.name for t in (await client.list_tools()).tools))
        for n, (name, args) in enumerate(calls, 1):
            res = await client.call_tool(name, args)
            failed += bool(res.is_error)
            print(f'--- {n:02d} {name}{" ERROR" if res.is_error else ""}')
            for c in res.content:
                if c.type == 'image':
                    path = out / f'{n:02d}-{name}{"-" + args["view"] if "view" in args else ""}.png'
                    path.write_bytes(base64.b64decode(c.data))
                    print('saved', path)
                else:
                    try:
                        print(json.dumps(json.loads(c.text), indent=1))
                    except ValueError:
                        print(c.text)
    return failed


if __name__ == '__main__':
    calls = json.load(sys.stdin if sys.argv[2] == '-' else open(sys.argv[2]))
    sys.exit(1 if asyncio.run(main(Path(sys.argv[1]), calls)) else 0)
