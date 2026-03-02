# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# Copyright © 2023 <your name>

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import time
import typing
import bittensor as bt
import json
from pathlib import Path

# Bittensor Miner Template:
import template

# import base miner class which takes care of most of the boilerplate
from template.base.miner import BaseMinerNeuron


class SynapseConfigManager:
    """Manages synapse configuration loading from file."""
    
    DEFAULT_GITHUB_URL = "https://github.com/plainbyte-dev/agent.git"
    
    def __init__(self, config_file: str = ".synapse_config.json"):
        """Initialize config manager."""
        self.config_file = Path(config_file)
        self._config = self._load_config()
    
    def _load_config(self) -> dict:
        """Load configuration from file."""
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)
                    bt.logging.info(f"Loaded synapse config from {self.config_file}")
                    return config
            except (json.JSONDecodeError, IOError) as e:
                bt.logging.warning(f"Failed to load config file: {e}")
                return {}
        return {}
    
    def get_github_url(self) -> str:
        """Get github_url from config or return default."""
        url = self._config.get('github_url', self.DEFAULT_GITHUB_URL)
        return url
    
    def reload(self):
        """Reload configuration from file (useful for hot-reloading)."""
        self._config = self._load_config()


class Miner(BaseMinerNeuron):
    """
    Your miner neuron class with CLI-managed configuration.
    
    This miner reads github_url from a configuration file that can be updated
    using the synapse_cli_bittensor.py tool without requiring miner restarts.
    
    Usage:
        # In one terminal, start the miner:
        python miner.py --netuid <netuid> --subtensor.network <network>
        
        # In another terminal, update the github_url:
        python synapse_cli_bittensor.py set --save https://github.com/yourorg/repo.git
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        
        # Initialize synapse configuration manager
        self.synapse_config = SynapseConfigManager()
        
        bt.logging.info(
            f"Miner initialized with github_url: {self.synapse_config.get_github_url()}"
        )

    async def forward(
        self, synapse: template.protocol.AgentSubmission
    ) -> template.protocol.AgentSubmission:
        """
        Forward method that uses CLI-configured github_url.
        
        The github_url is loaded from .synapse_config.json which can be updated
        using the synapse_cli_bittensor.py tool at runtime.
        
        Args:
            synapse: The incoming AgentSubmission synapse
            
        Returns:
            The synapse with github_url populated
        """
        # Get current github_url from config (can be updated without restart)
        synapse.github_url = self.synapse_config.get_github_url()
        
        bt.logging.info(f"Returning github_url: {synapse.github_url}")
        return synapse

    async def blacklist(
        self, synapse: template.protocol.AgentSubmission
    ) -> typing.Tuple[bool, str]:
       
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return True, "Missing dendrite or hotkey"

        # Define how miners should blacklist requests.
        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        if (
            not self.config.blacklist.allow_non_registered
            and synapse.dendrite.hotkey not in self.metagraph.hotkeys
        ):
            # Ignore requests from un-registered entities.
            bt.logging.trace(
                f"Blacklisting un-registered hotkey {synapse.dendrite.hotkey}"
            )
            return True, "Unrecognized hotkey"

        if self.config.blacklist.force_validator_permit:
            # If the config is set to force validator permit, then we should only allow requests from validators.
            if not self.metagraph.validator_permit[uid]:
                bt.logging.warning(
                    f"Blacklisting a request from non-validator hotkey {synapse.dendrite.hotkey}"
                )
                return True, "Non-validator hotkey"

        bt.logging.trace(
            f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}"
        )
        return False, "Hotkey recognized!"

    async def priority(self, synapse: template.protocol.AgentSubmission) -> float:
        """
        The priority function determines the order in which requests are handled. More valuable or higher-priority
        requests are processed before others. You should design your own priority mechanism with care.

        This implementation assigns priority to incoming requests based on the calling entity's stake in the metagraph.

        Args:
            synapse (template.protocol.AgentSubmission): The synapse object that contains metadata about the incoming request.

        Returns:
            float: A priority score derived from the stake of the calling entity.

        Miners may receive messages from multiple entities at once. This function determines which request should be
        processed first. Higher values indicate that the request should be processed first. Lower values indicate
        that the request should be processed later.
        """
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return 0.0

        # Define how miners should prioritize requests.
        caller_uid = self.metagraph.hotkeys.index(
            synapse.dendrite.hotkey
        )  # Get the caller index.
        priority = float(
            self.metagraph.S[caller_uid]
        )  # Return the stake as the priority.
        bt.logging.trace(
            f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}"
        )
        return priority


# This is the main function, which runs the miner.
if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"Miner running... {time.time()}")
            time.sleep(5)