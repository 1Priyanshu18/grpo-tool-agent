import random
from datetime import date, datetime, time, timedelta

from faker import Faker

TODAY = date(2026, 6, 15)
DAY_START = time(9, 0)
DAY_END = time(18, 0)

EVENT_TITLES = [
    "Project sync",
    "1:1",
    "Budget review",
    "Client call",
    "Design review",
    "Lunch",
    "Interview",
    "Quarterly planning",
    "Vendor meeting",
    "Team standup",
]
EMAILS = {
    "Invoice for last month": "Last month's invoice is attached. Tell me if anything looks off.",
    "Lunch this week?": "Are you free for lunch one of these days?",
    "Notes from the review": "Sharing my notes. The main open point is the timeline.",
    "Travel plan": "I've drafted the travel plan for the offsite. Could you check the dates?",
    "Quick question": "Do you know who owns the vendor contract now? I need a signature.",
    "Slides for Friday": "Here are the slides for Friday. Feel free to edit the last section.",
    "Contract draft": "The draft is ready for your comments. End of week is fine.",
    "Reminder about the report": "Just a reminder that the monthly report is due soon.",
}
TODO_TITLES = [
    "renew passport",
    "pay electricity bill",
    "book cab to airport",
    "send expense report",
    "call the bank",
    "buy printer ink",
    "update resume",
    "file tax return",
    "fix laptop charger",
    "order team lunch",
    "reply to landlord",
    "back up phone",
    "pick up dry cleaning",
    "renew gym membership",
    "plan Diwali party",
]


def build_world(seed):
    """Same seed, same world: contacts, events, emails and to-dos around TODAY."""
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)

    contacts = {}
    for i in range(1, rng.randint(15, 40) + 1):
        name = f"{fake.first_name()} {fake.last_name()}"
        email = name.lower().replace(" ", ".") + "@example.in"
        if any(c["email"] == email for c in contacts.values()):
            email = email.replace("@", f"{i}@")
        contacts[f"c{i}"] = {"name": name, "email": email}
    people = list(contacts.values())

    events = {}
    target = rng.randint(10, 30)
    while len(events) < target:
        day = TODAY + timedelta(days=rng.randint(-7, 14))
        if day.weekday() >= 5:
            continue
        start = datetime.combine(day, DAY_START) + timedelta(minutes=30 * rng.randint(0, 16))
        end = start + timedelta(minutes=rng.choice([30, 60, 90]))
        if end.time() > DAY_END or find_clash(events, start, end):
            continue
        events[f"e{len(events) + 1}"] = {
            "title": rng.choice(EVENT_TITLES),
            "start": start,
            "end": end,
            "attendees": [p["email"] for p in rng.sample(people, rng.randint(1, 3))],
        }

    emails = {}
    for i in range(1, rng.randint(20, 50) + 1):
        sender = rng.choice(people)
        first_name = sender["name"].split()[0]
        sent_at = datetime.combine(TODAY, DAY_START) - timedelta(
            minutes=rng.randint(30, 20 * 24 * 60)
        )
        subject = rng.choice(list(EMAILS))
        emails[f"m{i}"] = {
            "from": sender["email"],
            "subject": subject,
            "body": f"Hi,\n\n{EMAILS[subject]}\n\nThanks,\n{first_name}",
            "date": sent_at,
        }

    todos = {
        f"t{i}": {"title": title, "done": rng.random() < 0.3}
        for i, title in enumerate(rng.sample(TODO_TITLES, rng.randint(5, 15)), start=1)
    }
    return {"contacts": contacts, "events": events, "emails": emails, "todos": todos, "sent": []}


def find_clash(events, start, end, ignore_id=None):
    for event_id, event in events.items():
        if event_id != ignore_id and event["start"] < end and start < event["end"]:
            return event_id
    return None


def parse_slot(day, start):
    try:
        return datetime.combine(date.fromisoformat(day), time.fromisoformat(start))
    except ValueError:
        raise ValueError(
            f"Bad date or time: {day!r} {start!r}. Use YYYY-MM-DD and HH:MM."
        ) from None


def check_working_hours(start, end):
    if start.time() < DAY_START or end.time() > DAY_END or start.date() != end.date():
        raise ValueError("Events must fit between 09:00 and 18:00 on one day.")


class WorkspaceEnv:
    def reset(self, seed=0, **kwargs):
        self.world = build_world(seed)

    def _format_event(self, event_id):
        event = self.world["events"][event_id]
        names = {c["email"]: c["name"] for c in self.world["contacts"].values()}
        people = ", ".join(names.get(a, a) for a in event["attendees"]) or "nobody"
        return (
            f"{event_id}: {event['start']:%a %Y-%m-%d %H:%M}-{event['end']:%H:%M} "
            f"{event['title']} (with {people})"
        )

    def _get_event(self, event_id):
        if event_id not in self.world["events"]:
            raise ValueError(f"No event with id {event_id!r}. Use list_events to find ids.")
        return self.world["events"][event_id]

    def search_contacts(self, query: str) -> str:
        """
        Find contacts whose name or email contains the query.

        Args:
            query: Part of a name or email address, for example "Rahul".
        """
        q = query.lower().strip()
        found = [
            f"{cid}: {c['name']} <{c['email']}>"
            for cid, c in self.world["contacts"].items()
            if q in c["name"].lower() or q in c["email"]
        ]
        return "\n".join(found) or f"No contacts match {query!r}."

    def list_events(self, date: str) -> str:
        """
        List the calendar events on one day.

        Args:
            date: The day, as YYYY-MM-DD.
        """
        day = parse_slot(date, "00:00").date()
        ids = sorted(
            (eid for eid, e in self.world["events"].items() if e["start"].date() == day),
            key=lambda eid: self.world["events"][eid]["start"],
        )
        return "\n".join(self._format_event(eid) for eid in ids) or f"No events on {date}."

    def find_free_slot(self, date: str, duration_minutes: int, after: str = "09:00") -> str:
        """
        Find the earliest free slot on a day, between 09:00 and 18:00, on the half hour.

        Args:
            date: The day, as YYYY-MM-DD.
            duration_minutes: How long the slot must be.
            after: Earliest start time, as HH:MM. Defaults to 09:00.
        """
        start = parse_slot(date, after)
        if start.minute % 30:
            start += timedelta(minutes=30 - start.minute % 30)
        length = timedelta(minutes=duration_minutes)
        while start.time() >= DAY_START and (start + length).time() <= DAY_END:
            if not find_clash(self.world["events"], start, start + length):
                return f"Free: {date} {start:%H:%M}-{start + length:%H:%M}"
            start += timedelta(minutes=30)
        raise ValueError(f"No free {duration_minutes}-minute slot on {date} after {after}.")

    def create_event(
        self, title: str, date: str, start: str, duration_minutes: int, attendees: list[str]
    ) -> str:
        """
        Create a calendar event.

        Args:
            title: Short title of the event.
            date: The day, as YYYY-MM-DD.
            start: Start time, as HH:MM.
            duration_minutes: Length of the event in minutes.
            attendees: Email addresses of the people invited. Use an empty list for none.
        """
        begin = parse_slot(date, start)
        end = begin + timedelta(minutes=duration_minutes)
        check_working_hours(begin, end)
        known = {c["email"] for c in self.world["contacts"].values()}
        unknown = [a for a in attendees if a not in known]
        if unknown:
            raise ValueError(f"Unknown attendee email(s): {unknown}. Use search_contacts first.")
        clash = find_clash(self.world["events"], begin, end)
        if clash:
            raise ValueError(f"That time clashes with {self._format_event(clash)}.")
        event_id = f"e{max(int(k[1:]) for k in self.world['events']) + 1}"
        self.world["events"][event_id] = {
            "title": title,
            "start": begin,
            "end": end,
            "attendees": list(attendees),
        }
        return f"Created {self._format_event(event_id)}"

    def move_event(self, event_id: str, date: str, start: str) -> str:
        """
        Move an event to a new day and start time. Its length stays the same.

        Args:
            event_id: The event's id, for example "e4".
            date: The new day, as YYYY-MM-DD.
            start: The new start time, as HH:MM.
        """
        event = self._get_event(event_id)
        begin = parse_slot(date, start)
        end = begin + (event["end"] - event["start"])
        check_working_hours(begin, end)
        clash = find_clash(self.world["events"], begin, end, ignore_id=event_id)
        if clash:
            raise ValueError(f"That time clashes with {self._format_event(clash)}.")
        event["start"], event["end"] = begin, end
        return f"Moved {self._format_event(event_id)}"

    def cancel_event(self, event_id: str) -> str:
        """
        Cancel (delete) a calendar event.

        Args:
            event_id: The event's id, for example "e4".
        """
        self._get_event(event_id)
        text = self._format_event(event_id)
        del self.world["events"][event_id]
        return f"Cancelled {text}"

    def search_email(self, query: str) -> str:
        """
        Find emails whose sender, subject or body contains the query. Newest first.

        Args:
            query: Text to look for, for example a name or a word from the subject.
        """
        q = query.lower().strip()
        names = {c["email"]: c["name"] for c in self.world["contacts"].values()}
        found = []
        for mid, m in sorted(
            self.world["emails"].items(), key=lambda kv: kv[1]["date"], reverse=True
        ):
            sender = f"{names[m['from']]} <{m['from']}>"
            if any(q in text.lower() for text in (sender, m["subject"], m["body"])):
                found.append(f"{mid}: {m['date']:%Y-%m-%d} from {sender}: {m['subject']}")
        return "\n".join(found) or f"No emails match {query!r}."

    def read_email(self, email_id: str) -> str:
        """
        Read one email in full.

        Args:
            email_id: The email's id, for example "m7".
        """
        if email_id not in self.world["emails"]:
            raise ValueError(f"No email with id {email_id!r}. Use search_email to find ids.")
        m = self.world["emails"][email_id]
        header = f"From: {m['from']}\nDate: {m['date']:%Y-%m-%d %H:%M}\nSubject: {m['subject']}"
        return f"{header}\n\n{m['body']}"

    def send_email(self, to: list[str], subject: str, body: str) -> str:
        """
        Send an email.

        Args:
            to: Email addresses of the recipients.
            subject: The subject line.
            body: The text of the email.
        """
        known = {c["email"] for c in self.world["contacts"].values()}
        unknown = [a for a in to if a not in known]
        if not to or unknown:
            raise ValueError(
                f"Unknown recipient email(s): {unknown or to}. Use search_contacts first."
            )
        self.world["sent"].append({"to": list(to), "subject": subject, "body": body})
        return f"Sent {subject!r} to {', '.join(to)}."

    def add_todo(self, title: str) -> str:
        """
        Add an item to the to-do list.

        Args:
            title: What needs doing.
        """
        todo_id = f"t{max((int(k[1:]) for k in self.world['todos']), default=0) + 1}"
        self.world["todos"][todo_id] = {"title": title, "done": False}
        return f"Added to-do {todo_id}: {title}"

    def complete_todo(self, title: str) -> str:
        """
        Mark an open to-do as done.

        Args:
            title: The to-do's title, for example "renew passport".
        """
        open_todos = {tid: t for tid, t in self.world["todos"].items() if not t["done"]}
        for todo_id, todo in open_todos.items():
            if todo["title"].lower() == title.lower().strip():
                todo["done"] = True
                return f"Completed to-do {todo_id}: {todo['title']}"
        titles = [t["title"] for t in open_todos.values()]
        raise ValueError(f"No open to-do called {title!r}. Open to-dos: {titles}")
