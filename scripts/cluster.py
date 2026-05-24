#!/usr/bin/env python3
"""Run the clustering pipeline on an objdump file and export results.

Usage:
    python scripts/cluster.py <objdump_path> <output_json> [--endianness little|big] [--html report.html]

Example:
    python scripts/cluster.py input/firmware.asm output/clusters.json
    python scripts/cluster.py input/firmware.asm output/clusters.json --html output/report.html
    python scripts/cluster.py input/firmware.asm output/clusters.json --endianness big
"""

import argparse
import html
import json
import os
from pathlib import Path

from isatools.binary_utils import parse_objdump
from isatools.bootstrap import cluster_instructions, compute_token_stats
from agents.bootstrap import _build_clusters


def _build_result(clusters, instructions, args):
    """Build the JSON-serializable result dict."""
    result = {
        "source": args.objdump,
        "endianness": args.endianness,
        "total_instructions": len(instructions),
        "total_unique_instructions": sum(c.member_count for c in clusters.values()),
        "total_clusters": len(clusters),
        "clusters": [],
    }
    for cid in sorted(clusters):
        c = clusters[cid]
        result["clusters"].append({
            "id": c.id,
            "size": c.size,
            "type_pattern": list(c.type_pattern),
            "bit_mask": c.bit_mask,
            "member_count": c.member_count,
            "members": [
                {
                    "address": hex(m.address),
                    "bytes": m.raw_bytes.hex(),
                    "text": m.text,
                    "bits": m.bits,
                    "tokens": m.tokens,
                }
                for m in c.members
            ],
        })
    return result


def _print_summary(result):
    """Print a summary table to stdout."""
    print()
    print(f"{'ID':<15} {'Size':>4} {'Members':>7}  {'Bit Mask':<32}  Pattern")
    print("-" * 90)
    for entry in result["clusters"]:
        mask = entry["bit_mask"]
        if len(mask) > 32:
            mask = mask[:29] + "..."
        pattern = " ".join(entry["type_pattern"])
        if len(pattern) > 30:
            pattern = pattern[:27] + "..."
        print(
            f"{entry['id']:<15} {entry['size']:>4} {entry['member_count']:>7}"
            f"  {mask:<32}  {pattern}"
        )


def _render_bit_mask(mask):
    """Render a bit mask as colored HTML spans."""
    parts = []
    for ch in mask:
        if ch == "0":
            parts.append('<span class="bit-0">0</span>')
        elif ch == "1":
            parts.append('<span class="bit-1">1</span>')
        else:
            parts.append('<span class="bit-x">x</span>')
    return "".join(parts)


def _render_bits_with_mask(bits, mask):
    """Render instruction bits colored by the cluster's bit mask."""
    parts = []
    for i, ch in enumerate(bits):
        if i < len(mask) and mask[i] != "x":
            parts.append(f'<span class="bit-fixed">{ch}</span>')
        else:
            parts.append(f'<span class="bit-var">{ch}</span>')
    return "".join(parts)


def _generate_html(result):
    """Generate a self-contained HTML report string."""
    source = html.escape(result["source"])
    size_groups = {}
    for c in result["clusters"]:
        size_groups.setdefault(c["size"], []).append(c)

    # Build size distribution for summary
    size_dist_rows = ""
    for size in sorted(size_groups):
        clusters = size_groups[size]
        members = sum(c["member_count"] for c in clusters)
        size_dist_rows += (
            f"<tr><td>{size}-byte</td>"
            f"<td>{len(clusters)}</td>"
            f"<td>{members}</td></tr>\n"
        )

    # Build cluster rows
    cluster_rows = ""
    for c in result["clusters"]:
        esc_id = html.escape(c["id"])
        pattern = html.escape(" ".join(c["type_pattern"]))
        bit_mask_html = _render_bit_mask(c["bit_mask"])

        # Member rows
        member_rows = ""
        limit = min(len(c["members"]), 50)
        for m in c["members"][:limit]:
            bits_html = _render_bits_with_mask(m["bits"], c["bit_mask"])
            member_rows += (
                f'<tr class="member-row">'
                f'<td class="mono">{html.escape(m["address"])}</td>'
                f'<td class="mono">{html.escape(m["bytes"])}</td>'
                f'<td>{html.escape(m["text"])}</td>'
                f'<td class="mono bits-cell">{bits_html}</td>'
                f"</tr>\n"
            )
        truncated = ""
        if len(c["members"]) > limit:
            truncated = (
                f'<tr><td colspan="4" class="truncated">'
                f'... and {len(c["members"]) - limit} more members</td></tr>'
            )

        cluster_rows += f"""
        <tr class="cluster-row" onclick="toggleCluster('{esc_id}')">
            <td class="cluster-id">{esc_id}</td>
            <td class="center">{c["size"]}</td>
            <td class="center">{c["member_count"]}</td>
            <td class="mono pattern-cell">{pattern}</td>
            <td class="mono bits-cell">{bit_mask_html}</td>
        </tr>
        <tr class="cluster-detail" id="detail-{esc_id}">
            <td colspan="5">
                <table class="member-table">
                    <thead>
                        <tr>
                            <th>Address</th>
                            <th>Bytes</th>
                            <th>Text</th>
                            <th>Bits</th>
                        </tr>
                    </thead>
                    <tbody>
                        {member_rows}
                        {truncated}
                    </tbody>
                </table>
            </td>
        </tr>
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Clustering Report — {source}</title>
<style>
    :root {{
        --bg: #1a1a2e;
        --bg2: #16213e;
        --bg3: #0f3460;
        --fg: #e0e0e0;
        --fg-dim: #888;
        --accent: #e94560;
        --accent2: #533483;
        --green: #4ecca3;
        --yellow: #f0c040;
        --blue: #4ea8de;
        --border: #2a2a4a;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: var(--bg);
        color: var(--fg);
        padding: 24px;
        line-height: 1.5;
    }}
    h1 {{ color: var(--accent); margin-bottom: 4px; font-size: 1.6em; }}
    h2 {{ color: var(--green); margin: 24px 0 12px; font-size: 1.2em; }}
    .subtitle {{ color: var(--fg-dim); margin-bottom: 24px; font-size: 0.9em; }}
    .stats {{
        display: flex;
        gap: 16px;
        margin-bottom: 24px;
        flex-wrap: wrap;
    }}
    .stat-card {{
        background: var(--bg2);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 16px 24px;
        min-width: 160px;
    }}
    .stat-card .label {{ color: var(--fg-dim); font-size: 0.8em; text-transform: uppercase; }}
    .stat-card .value {{ font-size: 1.8em; font-weight: bold; color: var(--green); }}
    .size-table, .cluster-table, .member-table {{
        width: 100%;
        border-collapse: collapse;
        margin-bottom: 16px;
    }}
    th {{
        background: var(--bg3);
        color: var(--green);
        padding: 8px 12px;
        text-align: left;
        font-size: 0.85em;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        position: sticky;
        top: 0;
        z-index: 1;
    }}
    td {{ padding: 6px 12px; border-bottom: 1px solid var(--border); }}
    .center {{ text-align: center; }}
    .mono {{ font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace; font-size: 0.85em; }}
    .cluster-row {{
        cursor: pointer;
        transition: background 0.15s;
    }}
    .cluster-row:hover {{ background: var(--bg2); }}
    .cluster-row.active {{ background: var(--bg3); }}
    .cluster-id {{ color: var(--blue); font-weight: 600; }}
    .cluster-detail {{ display: none; }}
    .cluster-detail.open {{ display: table-row; }}
    .cluster-detail > td {{
        background: var(--bg2);
        padding: 12px;
        border-left: 3px solid var(--accent2);
    }}
    .member-table {{ margin: 0; }}
    .member-table th {{ background: var(--accent2); }}
    .member-row:hover {{ background: rgba(255,255,255,0.03); }}
    .bit-0 {{ color: var(--fg-dim); }}
    .bit-1 {{ color: var(--yellow); font-weight: bold; }}
    .bit-x {{ color: var(--accent); }}
    .bit-fixed {{ color: var(--fg-dim); }}
    .bit-var {{ color: var(--green); font-weight: bold; }}
    .bits-cell {{ word-break: break-all; max-width: 400px; letter-spacing: 0.5px; }}
    .pattern-cell {{ max-width: 300px; }}
    .truncated {{ color: var(--fg-dim); font-style: italic; text-align: center; }}
    .toolbar {{
        display: flex;
        gap: 12px;
        margin-bottom: 16px;
        align-items: center;
        flex-wrap: wrap;
    }}
    .toolbar input, .toolbar select {{
        background: var(--bg2);
        border: 1px solid var(--border);
        color: var(--fg);
        padding: 6px 12px;
        border-radius: 4px;
        font-size: 0.9em;
    }}
    .toolbar input {{ width: 260px; }}
    .toolbar input:focus, .toolbar select:focus {{ outline: none; border-color: var(--green); }}
    .toolbar label {{ color: var(--fg-dim); font-size: 0.85em; }}
    .match-count {{ color: var(--fg-dim); font-size: 0.85em; }}
    .size-table {{ max-width: 400px; }}
    .expand-controls {{ display: flex; gap: 8px; }}
    .expand-controls button {{
        background: var(--bg2);
        border: 1px solid var(--border);
        color: var(--fg-dim);
        padding: 4px 12px;
        border-radius: 4px;
        cursor: pointer;
        font-size: 0.8em;
    }}
    .expand-controls button:hover {{ border-color: var(--green); color: var(--fg); }}
</style>
</head>
<body>

<h1>Clustering Report</h1>
<div class="subtitle">{source} &mdash; {result["endianness"]} endian</div>

<div class="stats">
    <div class="stat-card">
        <div class="label">Total Instructions</div>
        <div class="value">{result["total_instructions"]:,}</div>
    </div>
    <div class="stat-card">
        <div class="label">Unique Instructions</div>
        <div class="value">{result["total_unique_instructions"]:,}</div>
    </div>
    <div class="stat-card">
        <div class="label">Clusters</div>
        <div class="value">{result["total_clusters"]}</div>
    </div>
</div>

<h2>Size Distribution</h2>
<table class="size-table">
    <thead><tr><th>Size</th><th>Clusters</th><th>Instructions</th></tr></thead>
    <tbody>{size_dist_rows}</tbody>
</table>

<h2>Clusters</h2>
<div class="toolbar">
    <input type="text" id="search" placeholder="Filter by ID, pattern, or text..." oninput="filterClusters()">
    <label>Size:
        <select id="sizeFilter" onchange="filterClusters()">
            <option value="">All</option>
            {"".join(f'<option value="{s}">{s}-byte</option>' for s in sorted(size_groups))}
        </select>
    </label>
    <label>Sort:
        <select id="sortBy" onchange="sortClusters()">
            <option value="id">ID</option>
            <option value="members-desc">Members (desc)</option>
            <option value="members-asc">Members (asc)</option>
            <option value="size">Size</option>
        </select>
    </label>
    <span class="match-count" id="matchCount"></span>
    <div class="expand-controls">
        <button onclick="expandAll()">Expand All</button>
        <button onclick="collapseAll()">Collapse All</button>
    </div>
</div>

<table class="cluster-table" id="clusterTable">
    <thead>
        <tr>
            <th>ID</th>
            <th class="center">Size</th>
            <th class="center">Members</th>
            <th>Pattern</th>
            <th>Bit Mask</th>
        </tr>
    </thead>
    <tbody>
        {cluster_rows}
    </tbody>
</table>

<script>
function toggleCluster(id) {{
    const detail = document.getElementById('detail-' + id);
    const row = detail.previousElementSibling;
    detail.classList.toggle('open');
    row.classList.toggle('active');
}}

function expandAll() {{
    document.querySelectorAll('.cluster-detail').forEach(d => {{
        if (d.style.display !== 'none') {{
            d.classList.add('open');
            d.previousElementSibling.classList.add('active');
        }}
    }});
}}

function collapseAll() {{
    document.querySelectorAll('.cluster-detail').forEach(d => {{
        d.classList.remove('open');
        d.previousElementSibling.classList.remove('active');
    }});
}}

function filterClusters() {{
    const query = document.getElementById('search').value.toLowerCase();
    const sizeFilter = document.getElementById('sizeFilter').value;
    const rows = document.querySelectorAll('.cluster-row');
    let visible = 0;

    rows.forEach(row => {{
        const detail = row.nextElementSibling;
        const text = row.textContent.toLowerCase() + detail.textContent.toLowerCase();
        const size = row.children[1].textContent.trim();
        const matchesQuery = !query || text.includes(query);
        const matchesSize = !sizeFilter || size === sizeFilter;
        const show = matchesQuery && matchesSize;

        row.style.display = show ? '' : 'none';
        detail.style.display = show ? '' : 'none';
        if (!show) detail.classList.remove('open');
        if (show) visible++;
    }});

    document.getElementById('matchCount').textContent =
        query || sizeFilter ? visible + ' of ' + rows.length + ' clusters' : '';
}}

function sortClusters() {{
    const tbody = document.querySelector('#clusterTable tbody');
    const pairs = [];
    const rows = tbody.querySelectorAll('.cluster-row');

    rows.forEach(row => {{
        pairs.push([row, row.nextElementSibling]);
    }});

    const sortBy = document.getElementById('sortBy').value;
    pairs.sort((a, b) => {{
        const rowA = a[0], rowB = b[0];
        if (sortBy === 'members-desc') {{
            return parseInt(rowB.children[2].textContent) - parseInt(rowA.children[2].textContent);
        }} else if (sortBy === 'members-asc') {{
            return parseInt(rowA.children[2].textContent) - parseInt(rowB.children[2].textContent);
        }} else if (sortBy === 'size') {{
            const s = parseInt(rowA.children[1].textContent) - parseInt(rowB.children[1].textContent);
            if (s !== 0) return s;
            return parseInt(rowB.children[2].textContent) - parseInt(rowA.children[2].textContent);
        }}
        return rowA.children[0].textContent.localeCompare(rowB.children[0].textContent);
    }});

    pairs.forEach(([row, detail]) => {{
        tbody.appendChild(row);
        tbody.appendChild(detail);
    }});
}}
</script>

</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(
        description="Cluster instructions from an objdump file and export results."
    )
    parser.add_argument("objdump", help="Path to objdump output file")
    parser.add_argument("output", help="Path to write the output JSON")
    parser.add_argument(
        "--endianness",
        choices=["little", "big"],
        default="little",
        help="Byte endianness (default: little)",
    )
    parser.add_argument(
        "--html",
        metavar="PATH",
        help="Also generate an HTML report at this path",
    )
    args = parser.parse_args()

    # Step 1: Parse
    instructions = parse_objdump(args.objdump)
    print(f"Parsed {len(instructions)} instructions from {args.objdump}")

    # Step 2: Cluster
    raw_clusters = cluster_instructions(instructions, args.endianness)
    clusters = _build_clusters(raw_clusters)
    print(f"Produced {len(clusters)} clusters")

    # Step 3: Build result
    result = _build_result(clusters, instructions, args)

    # Step 4: Write JSON
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {args.output}")

    # Step 5: HTML report
    if args.html:
        html_content = _generate_html(result)
        with open(args.html, "w") as f:
            f.write(html_content)
        print(f"Wrote {args.html}")

    # Step 6: Print summary
    _print_summary(result)


if __name__ == "__main__":
    main()
