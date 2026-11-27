"""`python -m fugal_subnet.inference.relay`: run the relay."""
import sys

from fugal_subnet.inference.relay.server import main

if __name__ == "__main__":
    sys.exit(main())
