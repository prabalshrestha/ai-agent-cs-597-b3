#****************************************************************************
# logger.py - LoggingObserver implemenation
# v1
# Boise State University CS 497
# Dr. Henderson
# Spring 2026
#
#
# LoggingObserver can be attached to the EventBus to monitor and display events
#----------------------------------------------------------------------------
from lib.events import EventBus, EventType, GameEvent

class LoggingObserver:
    """
    Subscribes to all events and prints them.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def attach(self, bus: EventBus) -> "LoggingObserver":
        bus.subscribe(self.handle_event)
        return self

    def handle_event(self, event: GameEvent) -> None:
        if event.type == EventType.TRACE and not self.verbose:
            return
        print(f"[{event.type:>14}] {event.payload}")
