"""Every iOS app takes its App Transport Security policy from one shared xcodegen template, scripts/ios/ats.json.

The apps load plain `rerun+http` from LAN hosts (IP addresses, `.local`) and from Tailscale MagicDNS names
(`<machine>.<tailnet>.ts.net`). Since iOS 10, ATS ignores `NSAllowsArbitraryLoads` when `NSAllowsLocalNetworking`
(or one of the other narrower global keys) is present, so a plist that sets both allows only local hosts and blocks
`*.ts.net` over HTTP. The shared policy therefore allows local networking plus an `NSExceptionDomains` entry for
`ts.net`, and never relies on `NSAllowsArbitraryLoads`. These checks read the files as text and JSON, so they need no
Mac and no YAML parser.
"""

import json
import re
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
ATS_TEMPLATE: Path = REPO_ROOT / "scripts/ios/ats.json"
# Keys that make iOS ignore NSAllowsArbitraryLoads (Apple's NSAllowsArbitraryLoads documentation).
NARROW_GLOBAL_KEYS: frozenset[str] = frozenset({"NSAllowsLocalNetworking", "NSAllowsArbitraryLoadsForMedia", "NSAllowsArbitraryLoadsInWebContent"})


def _ios_projects() -> list[Path]:
    """Every xcodegen spec in the repo that declares an iOS target."""
    return sorted(p for p in (REPO_ROOT / "packages").glob("**/project.yml") if "platform: iOS" in p.read_text() and ".pixi" not in p.parts)


def test_shared_ats_allows_tailscale_http_without_arbitrary_loads() -> None:
    ats: dict = json.loads(ATS_TEMPLATE.read_text())["targetTemplates"]["AppTransportSecurity"]["info"]["properties"]["NSAppTransportSecurity"]
    assert ats.get("NSAllowsLocalNetworking") is True, "LAN hosts (IP addresses, .local) need NSAllowsLocalNetworking"
    assert "NSAllowsArbitraryLoads" not in ats, "iOS ignores NSAllowsArbitraryLoads next to NSAllowsLocalNetworking; do not rely on it"
    assert ats.keys() & NARROW_GLOBAL_KEYS == {"NSAllowsLocalNetworking"}, "the media and web-content keys open every domain; use NSExceptionDomains"
    tailnet: dict = ats["NSExceptionDomains"]["ts.net"]
    assert tailnet == {"NSIncludesSubdomains": True, "NSExceptionAllowsInsecureHTTPLoads": True}


def test_every_ios_app_uses_the_shared_ats_template() -> None:
    projects: list[Path] = _ios_projects()
    assert projects, "expected at least one iOS xcodegen project under packages/"
    for project in projects:
        text: str = project.read_text()
        assert "NSAppTransportSecurity" not in text, f"{project.relative_to(REPO_ROOT)}: set ATS only in {ATS_TEMPLATE.relative_to(REPO_ROOT)}"
        if "NSLocalNetworkUsageDescription" not in text:
            continue  # this spec's apps make no network loads
        includes: list[str] = re.findall(r"^\s*-\s*(\S+ats\.json)\s*$", text, flags=re.MULTILINE)
        assert [(project.parent / inc).resolve() for inc in includes] == [ATS_TEMPLATE], f"{project.relative_to(REPO_ROOT)}: include {ATS_TEMPLATE.name} once"
        assert "templates: [AppTransportSecurity]" in text, f"{project.relative_to(REPO_ROOT)}: the networked app target must use templates: [AppTransportSecurity]"
