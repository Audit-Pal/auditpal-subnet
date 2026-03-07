#!/usr/bin/env python3
"""
CLI tool for managing synapse github_url in Bittensor miners.
Integrates with template.protocol.AgentSubmission forwarding.
"""
#!/usr/bin/env python3
import argparse
import sys
import json
from pathlib import Path
from typing import Optional, Dict, Any


class SynapseConfig:
    """Configuration manager for synapse settings."""
    
    DEFAULT_GITHUB_URL = "https://github.com/plainbyte-dev/agent.git"
    
    def __init__(self, config_file: str = ".synapse_config.json"):
        """Initialize configuration manager."""
        self.config_file = Path(config_file)
        self.config: Dict[str, Any] = self._load()
    
    def _load(self) -> Dict[str, Any]:
        """Load configuration from file or return defaults."""
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                print(f"⚠️  Warning: Could not load config file: {e}", file=sys.stderr)
                return {}
        return {}
    
    def save(self):
        """Persist configuration to file."""
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_file, 'w') as f:
            json.dump(self.config, f, indent=2)
        print(f"✓ Configuration saved to {self.config_file}")
    
    def get_github_url(self) -> str:
        """Get github_url, returning default if not configured."""
        return self.config.get('github_url', self.DEFAULT_GITHUB_URL)
    
    def set_github_url(self, url: str, save: bool = False) -> str:
        """Set github_url and optionally persist."""
        self.config['github_url'] = url
        if save:
            self.save()
        return url
    
    def display(self):
        """Display current configuration."""
        print("\n" + "=" * 60)
        print("Current Synapse Configuration")
        print("=" * 60)
        print(json.dumps(self.config, indent=2))
        print("=" * 60 + "\n")
    
    def validate_url(self, url: str) -> bool:
        """Basic validation for GitHub URLs."""
        return url.startswith(('http://', 'https://')) and '.git' in url


class SynapseCLI:
    """CLI interface for synapse management."""
    
    def __init__(self, config: Optional[SynapseConfig] = None):
        """Initialize CLI with configuration."""
        self.config = config or SynapseConfig()
    
    def cmd_set(self, args):
        """Handle 'set' command."""
        url = args.github_url

        if not url:
            print("❌ --github-url is required for the set command.")
            print("   Usage: auditpal set --github-url https://github.com/org/repo.git")
            return 1

        if not self.config.validate_url(url):
            print(f"❌ Invalid GitHub URL: {url}")
            print("   Expected format: https://github.com/org/repo.git")
            return 1
        
        self.config.set_github_url(url, save=args.save)
        print(f"✓ GitHub URL set to: {url}")
        if args.save:
            print("✓ Configuration persisted to file")
        return 0
    
    def cmd_get(self, args):
        """Handle 'get' command."""
        url = self.config.get_github_url()
        print(f"\nGitHub URL: {url}\n")
        return 0
    
    def cmd_config(self, args):
        """Handle 'config' command."""
        self.config.display()
        return 0
    
    def cmd_reset(self, args):
        """Handle 'reset' command."""
        default_url = SynapseConfig.DEFAULT_GITHUB_URL
        self.config.set_github_url(default_url, save=True)
        print(f"✓ Reset to default: {default_url}")
        return 0
    
    def cmd_clear(self, args):
        """Handle 'clear' command."""
        self.config.config = {}
        if self.config.config_file.exists():
            self.config.config_file.unlink()
        print(f"✓ Configuration cleared")
        return 0
    
    def cmd_validate(self, args):
        """Handle 'validate' command."""
        url = self.config.get_github_url()
        is_valid = self.config.validate_url(url)
        
        if is_valid:
            print(f"✓ Valid GitHub URL: {url}")
            return 0
        else:
            print(f"❌ Invalid GitHub URL: {url}")
            return 1


def create_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        prog='auditpal',
        description="Bittensor Synapse Configuration Manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Set github URL (temporary)
  auditpal set --github-url https://github.com/yourorg/repo.git

  # Set and save to config file
  auditpal set --save --github-url https://github.com/yourorg/repo.git

  # Get current github URL
  auditpal get

  # Display all configuration
  auditpal config

  # Reset to default
  auditpal reset

  # Validate current configuration
  auditpal validate

  # Clear all configuration
  auditpal clear

  # Use custom config file
  auditpal --config /path/to/config.json set --save --github-url <url>
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='.synapse_config.json',
        help='Path to configuration file (default: .synapse_config.json)'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    subparsers.required = False
    
    # Set command
    set_parser = subparsers.add_parser('set', help='Set the github_url')
    set_parser.add_argument(
        '--github-url',
        dest='github_url',
        required=True,
        help='GitHub repository URL (e.g. https://github.com/org/repo.git)'
    )
    set_parser.add_argument(
        '--save', '-s',
        action='store_true',
        help='Persist configuration to file'
    )
    
    # Get command
    subparsers.add_parser('get', help='Display current github_url')
    
    # Config command
    subparsers.add_parser('config', help='Display full configuration')
    
    # Reset command
    subparsers.add_parser('reset', help='Reset to default github_url')
    
    # Validate command
    subparsers.add_parser('validate', help='Validate current configuration')
    
    # Clear command
    subparsers.add_parser('clear', help='Clear all configuration')
    
    return parser


def main():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Initialize config and CLI
    config = SynapseConfig(config_file=args.config)
    cli = SynapseCLI(config=config)
    
    # Route commands
    command_map = {
        'set': cli.cmd_set,
        'get': cli.cmd_get,
        'config': cli.cmd_config,
        'reset': cli.cmd_reset,
        'validate': cli.cmd_validate,
        'clear': cli.cmd_clear,
    }
    
    if args.command in command_map:
        return command_map[args.command](args)
    else:
        parser.print_help()
        return 0


if __name__ == '__main__':
    sys.exit(main())