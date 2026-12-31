Agent Standards: Installation and Setup
=======================================

How to add the agent standards to the instruction files your coding agents read, at the user
level and in a project, and how to update or remove them.

What it is
----------

``agent-standards/`` is a standalone package in this repository. It is **not** a plugin: it adds
no skills, commands, agents or hooks, and you do not install it through the marketplace. It is a
set of written rules plus an installer that puts them where each tool looks for instructions.

There are two levels, and you can use either one alone:

.. list-table::
   :header-rows: 1

   * - Level
     - What the rules cover
     - Where they go
   * - User
     - How agents work everywhere: evidence and honesty, how much to do without asking, git
       authorization, trust boundaries, multi-agent conduct. No language rules.
     - Files in your home directory, one per tool
   * - Project
     - How one repository must be built: numerical integrity, verification, and the language
       rules for the profile you choose
     - ``AGENTS.md`` and ``CLAUDE.md`` at the repository root

Supported tools: Claude Code, Codex and Antigravity, plus OMP on request.

Prerequisites
-------------

- A clone of this repository.
- Python 3.12 or newer. The installer uses only the standard library, so there is nothing else
  to install.

Every command below is run from the ``agent-standards/`` folder:

.. code-block:: bash

   git clone https://github.com/imewei/MyClaude.git
   cd MyClaude/agent-standards

Before you start
----------------

**Installing and removing write nothing unless you pass** ``--apply``. Without it, ``user`` and
``project`` are dry runs that print what they would do. ``rollback <stamp>`` has no dry run: it
acts at once.

**Your own content is kept.** The installer writes the rules between two marker lines, called a
managed block:

.. code-block:: text

   <!-- agent-standards:begin user 1.0.0-rc.3 -->
   ...the rules...
   <!-- agent-standards:end -->

- If the file already exists, the block is added at the end. Everything outside the block stays
  exactly as you wrote it. The one exception: if your file does not end with a newline, one is
  added so the marker starts on its own line.
- If the file does not exist, it is created with only the block.
- Running the installer again replaces the block in place. Edit your own lines freely; do not
  edit inside the block, because the next update overwrites it.
- Every file that is changed is backed up first, under
  ``~/.config/agent-standards/backups/<stamp>/``.

User-level install
------------------

.. code-block:: bash

   python scripts/install.py user                         # dry run
   python scripts/install.py user --apply                 # install for Claude Code, Codex, Antigravity
   python scripts/install.py user --apply --only codex    # one tool (comma-separated list)
   python scripts/install.py user --apply --include-omp   # also the OMP file

The dry run lists one line per file with what would happen: ``create``, ``add block``,
``update block``, ``convert``, ``unchanged`` or ``remove``. For example, with an existing
``~/.claude/CLAUDE.md`` and no other files:

.. code-block:: text

   create       ~/.config/agent-standards/AGENTS.md
   add block    ~/.claude/CLAUDE.md
   create       ~/.codex/AGENTS.md
   create       ~/.gemini/AGENTS.md
   Dry run: nothing written. Rerun with --apply to make these changes.

.. list-table:: Files written at the user level
   :header-rows: 1

   * - Tool
     - File
     - What the block holds
   * - (shared)
     - ``~/.config/agent-standards/AGENTS.md``
     - No block. The installer owns this file and writes it whole. Do not keep your own notes
       in it.
   * - Claude Code
     - ``~/.claude/CLAUDE.md``
     - One import line, ``@~/.config/agent-standards/AGENTS.md``, and the Claude-specific lines
   * - Codex
     - ``~/.codex/AGENTS.md``, or ``$CODEX_HOME/AGENTS.md`` when that variable is set
     - The full user-level text (Codex has no import syntax)
   * - Antigravity
     - ``~/.gemini/AGENTS.md``
     - The full user-level text
   * - OMP
     - ``~/.omp/agent/AGENTS.md``
     - The full user-level text. This location is unverified, so it is installed only with
       ``--include-omp`` or ``--only omp``.

``--only`` takes any of ``canonical`` (the shared file), ``claude``, ``codex``, ``antigravity``
and ``omp``. ``--only claude`` also installs the shared file, because the Claude block imports it.

After the install, an existing ``~/.claude/CLAUDE.md`` looks like this:

.. code-block:: text

   # My rules

   Use tabs.
   <!-- agent-standards:begin user 1.0.0-rc.3 -->
   @~/.config/agent-standards/AGENTS.md

   ## Claude Code

   - **SHOULD** use Plan Mode for ambiguous requirements ...
   <!-- agent-standards:end -->

Project-level install
---------------------

Choose the profile that matches the repository:

.. list-table::
   :header-rows: 1

   * - Profile
     - Use it for
   * - ``julia-sciml``
     - Julia SciML code
   * - ``python-jax``
     - Python JAX code
   * - ``mixed-julia-jax``
     - A repository with both; it holds both language rule sets plus the cross-language rules

.. code-block:: bash

   python scripts/install.py project /path/to/repo --profile python-jax           # dry run
   python scripts/install.py project /path/to/repo --profile python-jax --apply

This writes two files at the repository root:

- ``AGENTS.md`` gets a block with the full rule text for the profile. Codex and Antigravity read
  this file directly.
- ``CLAUDE.md`` gets a block with ``@AGENTS.md`` and the Claude-specific lines, so Claude Code
  loads the same rules through the import.

An existing ``CLAUDE.md`` with one line of your own looks like this afterwards:

.. code-block:: text

   # Project notes
   <!-- agent-standards:begin python-jax 1.0.0-rc.3 -->
   @AGENTS.md

   # Claude Code integration
   ...
   <!-- agent-standards:end -->

Installing a different profile later replaces the block, and the dry run says so:

.. code-block:: text

   update block /path/to/repo/AGENTS.md  (python-jax 1.0.0-rc.3 -> julia-sciml 1.0.0-rc.3)

Commit both files so collaborators and their agents get the same rules. Backups and the install
record stay in your home directory, so nothing extra is left in the repository.

Claude Code permission rules
----------------------------

The written rules ask agents to get approval before risky git operations. Claude Code can also
enforce part of that. ``agent-standards/adapters/claude-settings.json`` is a starter set of
permission rules; the installer does not apply it, so merge it by hand into the repository's
``.claude/settings.json``:

.. code-block:: json

   {
     "permissions": {
       "allow": ["Bash(git push *)", "Bash(gh release *)", "Bash(git reset *)",
                 "Bash(git rebase *)"],
       "deny": ["Bash(git push --force *)", "Bash(git push -f *)",
                "Bash(git push --force-with-lease *)", "Read(./.env)", "Read(./.env.*)"],
       "ask": ["Bash(git push * --force*)", "Bash(git push * -f*)", "Bash(git push * +*)",
               "Bash(git push *--delete*)", "Bash(git push * :*)", "Bash(gh pr create *)",
               "Bash(gh pr merge *)", "Bash(git clean *)", "Bash(git branch -D *)",
               "Bash(bash *flow.sh ship *)"]
     }
   }

- ``deny`` rules are refused outright: force pushes and reading ``.env`` files.
- ``ask`` rules stop for your confirmation each time: a push with a later force flag or one that
  deletes a remote branch, opening or merging a pull request, ``git clean``, and ``git branch -D``.
- ``allow`` rules run without a prompt: other pushes, ``git reset`` (``--hard`` included),
  ``git rebase`` and ``gh release``. The written rules still require your authorization for each.

If the file already has ``permissions.allow``, ``deny`` or ``ask`` lists, add these entries to
them; do not replace the lists. These rules are a starter, not a security boundary: they match
command text, so a differently spelled command is not caught.

Verifying
---------

Start a new session in each tool and ask it which policy it has loaded. It should report these
lines:

- User level: ``Policy: agent-standards-user 1.0.0-rc.3``
- Project level: ``Policy: scientific-agent-standards 1.0.0-rc.3 (python-jax)`` (with your
  profile name)

Whether a tool loads a file depends on the tool's version.
``agent-standards/tests/agent-loading/README.md`` has the full manual checks for discovery,
precedence and compliance, including how to test in an isolated home directory first.

Updating
--------

.. code-block:: bash

   git pull
   python scripts/install.py user            # shows: update block ... (user 1.0.0-rc.3 -> user <new>)
   python scripts/install.py user --apply
   python scripts/install.py project /path/to/repo --profile python-jax --apply

Rerunning the same command when nothing changed prints ``unchanged`` for each file and
``nothing to change``.

Removing and rolling back
-------------------------

.. code-block:: bash

   python scripts/install.py user --remove            # dry run
   python scripts/install.py user --remove --apply
   python scripts/install.py project /path/to/repo --remove --apply
   python scripts/install.py rollback <stamp>         # undo one run

- ``--remove`` deletes the block and nothing outside it. A file the installer created, and
  that holds nothing else, is deleted. A file that was yours keeps your content.
- At the user level, ``--remove`` without ``--only`` also checks the OMP file.
- The shared ``~/.config/agent-standards/AGENTS.md`` is deleted when ``~/.claude/CLAUDE.md`` no
  longer has an ``@`` import of ``.config/agent-standards/AGENTS.md`` (home, relative or absolute path). Only
  that one file is checked: if you import the shared file from somewhere else, remove that
  import yourself.
- Each ``--apply`` run that changes something prints a stamp. ``rollback <stamp>`` puts back
  the files as they were before that run, including after a ``--remove``. Records are in
  ``~/.config/agent-standards/installs/``, backups in ``~/.config/agent-standards/backups/``.
- Rollback leaves alone any file you edited or deleted after that run, and reports it. Once you
  have dealt with those files, the same ``rollback`` command can be run again: it handles only
  the files it left alone.
- If an ``--apply`` run fails partway (or you press Ctrl-C), it undoes its own changes at once
  and there is nothing to roll back. A file you changed while it ran is reported and left as it
  is; its earlier content is in the backups folder. If any file could not be undone, the run
  prints a ``rollback`` command to finish once you have sorted it out.

Exit codes
----------

For scripts that call the installer:

.. list-table::
   :header-rows: 1

   * - Code
     - Meaning
   * - 0
     - Done, nothing to change, or a dry run that found no errors
   * - 1
     - Nothing written: a preflight error or an unknown rollback stamp. Or a partial rollback: it
       undid what it could and left the reported files alone; rerun it once they are sorted out
   * - 2
     - Nothing written: a blocking finding without ``--force``, or a command line the
       installer could not parse
   * - 3
     - A write failed or was interrupted, and the run undid its own changes, except any file it
       reported as ``ROLLBACK PROBLEM``

How the two levels combine
--------------------------

No tool gives user-level rules priority over project rules, so keep the two from disagreeing.

- **Claude Code** loads user files and then project files; neither overrides the other.
- **Codex** joins the global file and the project files. By default it reads 32,768 bytes of
  project files, and shows a warning when all of them together with the global file are larger.
- **Antigravity** combines every rule file it finds, with a limit of 24,000 bytes per file.

The installer warns when a file would be larger than its tool's limit after the change: 24,000
bytes for ``~/.gemini/AGENTS.md``, 32,768 bytes for ``~/.codex/AGENTS.md``, and 24,000 bytes
for a project ``AGENTS.md`` (the lower limit, because both tools read it). It is a warning, not
a refusal. The block goes at the end of the file, so it is the rules that would be cut off.

Troubleshooting
---------------

``BLOCKING: ... AGENTS.override.md exists``
   Codex reads ``AGENTS.override.md`` instead of the ``AGENTS.md`` beside it, in ``~/.codex`` or in
   the repository root, so the installed rules
   would be ignored. Remove or empty the override file, or pass ``--force`` to install anyway.

``BLOCKING: ... is a symlink``
   Installing would replace the link with a regular file. Edit the link's target yourself, or
   pass ``--force`` if replacing the link is what you want.

``error: ... are the same file``
   Two targets are one file on disk, most often a ``CLAUDE.md`` that links to ``AGENTS.md``.
   Delete the link and rerun: the installer then creates a ``CLAUDE.md`` that imports
   ``AGENTS.md``. The other cause is ``CODEX_HOME`` set to another tool's folder.

``error: ... expected one begin marker followed by one end marker``
   A marker line was deleted, duplicated or edited. Open the file, make sure there is exactly
   one ``<!-- agent-standards:begin ... -->`` line followed by one
   ``<!-- agent-standards:end -->`` line (or delete both and everything between them), and run
   the command again.

``warning: ... contains an older copy of the standards outside a block``
   The file holds rule text from an earlier whole-file install or a hand copy: a line starting
   ``Policy: agent-standards-user``, ``Policy: scientific-agent-standards`` or
   ``# Claude Code integration``, or the ``@~/.config/agent-standards/AGENTS.md`` import,
   outside the block. The installer never
   deletes lines outside its block, so delete that older text by hand; otherwise the tool loads
   the rules twice.

``warning: ... would be N bytes, over the ...-byte limit``
   Shorten your own part of the file, or move some of it to a separate file that the tool also
   loads.

``error: ... is stale`` or ``is missing``
   The generated files do not match their sources. Run ``python scripts/generate_templates.py``
   and try again. This only happens after editing the package itself.

The tool does not report the ``Policy:`` line
   Check that the file is where the tool looks (see the table above), that you started a new
   session, and for Codex that ``CODEX_HOME`` points where you expect. Then follow
   ``agent-standards/tests/agent-loading/README.md``.
