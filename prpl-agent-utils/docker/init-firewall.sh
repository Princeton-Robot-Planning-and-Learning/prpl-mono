#!/bin/bash
# Network firewall for the prpl-agent-sandbox container.
#
# Adapted from the official Claude Code devcontainer:
# https://github.com/anthropics/claude-code/blob/main/.devcontainer/init-firewall.sh
#
# Regular runs allow the provider domains, GitHub, PyPI, SSH and the host
# subnet. Strict runs use only the supplied domains and optional host port,
# in addition to DNS and loopback.
#
# Requires --cap-add=NET_ADMIN --cap-add=NET_RAW on docker run.
# PRPL_AGENT_FIREWALL_STRICT=1 additionally removes SSH/GitHub/telemetry and
# blocks host access unless PRPL_AGENT_FIREWALL_HOST_PORT is set.
set -euo pipefail
IFS=$'\n\t'

STRICT="${PRPL_AGENT_FIREWALL_STRICT:-0}"

# Extract Docker's internal DNS NAT rules BEFORE flushing anything.
DOCKER_DNS_RULES=$(iptables-save -t nat | grep "127.0.0.11" || true)

# Flush all existing rules and ipsets.
iptables -F
iptables -X
iptables -t nat -F
iptables -t nat -X
iptables -t mangle -F
iptables -t mangle -X
ipset destroy allowed-domains 2>/dev/null || true

# Restore Docker's internal DNS NAT rules so container DNS still resolves.
if [ -n "$DOCKER_DNS_RULES" ]; then
    iptables -t nat -N DOCKER_OUTPUT 2>/dev/null || true
    iptables -t nat -N DOCKER_POSTROUTING 2>/dev/null || true
    echo "$DOCKER_DNS_RULES" | xargs -L 1 iptables -t nat
fi

# Allow outbound DNS (UDP 53) and inbound DNS responses.
iptables -A OUTPUT -p udp --dport 53 -j ACCEPT
iptables -A INPUT  -p udp --sport 53 -j ACCEPT

# Only regular containers can initiate SSH connections.
if [ "$STRICT" != "1" ]; then
    iptables -A OUTPUT -p tcp --dport 22 -j ACCEPT
    iptables -A INPUT  -p tcp --sport 22 -m state --state ESTABLISHED -j ACCEPT
fi

# Allow loopback.
iptables -A INPUT  -i lo -j ACCEPT
iptables -A OUTPUT -o lo -j ACCEPT

# Create the allowed-domains ipset (CIDR support).
ipset create allowed-domains hash:net

if [ "$STRICT" != "1" ]; then
    # Add GitHub IP ranges (web + api + git).
    gh_ranges=$(curl -s https://api.github.com/meta)
    echo "$gh_ranges" | jq -r '(.web + .api + .git)[]' | aggregate -q | while read -r cidr; do
        if echo "$cidr" | grep -qE '^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}/[0-9]{1,2}$'; then
            ipset add -exist allowed-domains "$cidr"
        fi
    done
fi

# Regular runs also allow Claude Code and Python package services.
BASE_DOMAINS=()
if [ "$STRICT" != "1" ]; then
    BASE_DOMAINS+=("api.anthropic.com" "pypi.org" "files.pythonhosted.org" "sentry.io" "statsig.anthropic.com" "statsig.com")
fi
for domain in "${BASE_DOMAINS[@]}"; do
    ips=$(dig +noall +answer A "$domain" | awk '$4 == "A" {print $5}')
    if [ -z "$ips" ]; then
        echo "WARNING: could not resolve $domain" >&2
        continue
    fi
    while IFS= read -r ip; do
        if [ -n "$ip" ] && echo "$ip" | grep -qE '^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$'; then
            ipset add -exist allowed-domains "$ip"
        fi
    done <<< "$ips"
done

# Whitelist extra domains passed via PRPL_AGENT_FIREWALL_EXTRA_DOMAINS
# (comma-separated list, e.g. "api.openai.com,api.groq.com").
if [ -n "${PRPL_AGENT_FIREWALL_EXTRA_DOMAINS:-}" ]; then
    IFS=',' read -ra EXTRA_DOMAINS <<< "$PRPL_AGENT_FIREWALL_EXTRA_DOMAINS"
    for domain in "${EXTRA_DOMAINS[@]}"; do
        domain=$(echo "$domain" | xargs)  # trim whitespace
        if [ -z "$domain" ]; then
            continue
        fi
        ips=$(dig +noall +answer A "$domain" | awk '$4 == "A" {print $5}')
        if [ -z "$ips" ]; then
            echo "WARNING: could not resolve extra domain $domain" >&2
            continue
        fi
        while IFS= read -r ip; do
            if [ -n "$ip" ] && echo "$ip" | grep -qE '^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$'; then
                ipset add allowed-domains "$ip" -exist
            fi
        done <<< "$ips"
    done
fi

# Allow a host-side network: the whole /24 both ways, or under the strict
# firewall only outbound TCP to the env server's port (replies come back through
# the ESTABLISHED rule below).
allow_host_network() {
    if [ "$STRICT" = "1" ]; then
        if [ -n "${PRPL_AGENT_FIREWALL_HOST_PORT:-}" ]; then
            iptables -A OUTPUT -p tcp -d "$1" --dport "$PRPL_AGENT_FIREWALL_HOST_PORT" -j ACCEPT
        fi
    else
        iptables -A INPUT  -s "$1" -j ACCEPT
        iptables -A OUTPUT -d "$1" -j ACCEPT
    fi
}

# Allow host network (/24 of the default gateway).
HOST_IP=$(ip route | grep default | awk '{print $3}' | head -1)
HOST_NETWORK=$(echo "$HOST_IP" | sed 's/\.[0-9]*$/.0\/24/')
allow_host_network "$HOST_NETWORK"

# Docker Desktop can place its host on a separate subnet. Only open a
# route to an explicitly configured environment server there.
if [ "$STRICT" = "1" ] && [ -n "${PRPL_AGENT_FIREWALL_HOST_PORT:-}" ]; then
    DOCKER_HOST_IP=$(getent ahosts host.docker.internal 2>/dev/null \
        | awk '$1 ~ /^[0-9.]+$/ {print $1; exit}' || true)
    if [ -n "$DOCKER_HOST_IP" ]; then
        allow_host_network "$DOCKER_HOST_IP"
    fi
fi

# Set default-deny policies.
iptables -P INPUT   DROP
iptables -P FORWARD DROP
iptables -P OUTPUT  DROP

# Allow established / related connections.
iptables -A INPUT  -m state --state ESTABLISHED,RELATED -j ACCEPT
iptables -A OUTPUT -m state --state ESTABLISHED,RELATED -j ACCEPT

# Allow outbound to whitelisted IPs only.
iptables -A OUTPUT -m set --match-set allowed-domains dst -j ACCEPT

# Reject everything else immediately.
iptables -A OUTPUT -j REJECT --reject-with icmp-admin-prohibited

# Sanity check: example.com must be blocked.
if curl --connect-timeout 5 -s https://example.com > /dev/null 2>&1; then
    echo "ERROR: firewall misconfigured — example.com is reachable" >&2
    exit 1
fi

echo "Firewall initialized: outbound restricted to whitelisted domains."
