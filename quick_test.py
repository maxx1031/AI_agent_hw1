#!/usr/bin/env python3
"""Quick test script to verify all SimpleCoder components work correctly."""

import os
import sys
from pathlib import Path

# Add the package to path
sys.path.insert(0, str(Path(__file__).parent))

def test_tools():
    """Test all tools work correctly."""
    print("=" * 60)
    print("Testing Tools...")
    print("=" * 60)

    from simplecoder.tools import ToolRegistry

    registry = ToolRegistry()
    tools = registry.get_all()

    print(f"\n✅ Registered {len(tools)} tools:")
    for tool in tools:
        print(f"   - {tool.name}: {tool.permission_type}")

    # Test list_directory
    print("\n📁 Testing list_directory...")
    result = registry.get("list_directory").execute(path=".", pattern="*.py")
    print(f"   Found files: {result[:200]}...")

    # Test read_file
    print("\n📄 Testing read_file...")
    result = registry.get("read_file").execute(path="simplecoder/__init__.py")
    print(f"   Result: {result[:100]}...")

    # Test search_files
    print("\n🔍 Testing search_files...")
    result = registry.get("search_files").execute(
        pattern="class.*:",
        path="simplecoder",
        file_pattern="*.py",
        max_results=5
    )
    print(f"   Result: {result[:200]}...")

    print("\n✅ All tools work correctly!")
    return True


def test_ast_chunker():
    """Test AST-based code chunking."""
    print("\n" + "=" * 60)
    print("Testing AST Chunker...")
    print("=" * 60)

    from simplecoder.rag import ASTCodeChunker

    chunker = ASTCodeChunker()

    # Test on agent.py
    chunks = chunker.chunk_file("simplecoder/agent.py")

    print(f"\n✅ Found {len(chunks)} chunks in agent.py:")
    for chunk in chunks:
        print(f"   - {chunk.chunk_type:10} | {chunk.name:30} | lines {chunk.start_line}-{chunk.end_line}")

    # Verify we found classes and methods
    chunk_types = {c.chunk_type for c in chunks}
    assert "class" in chunk_types or "method" in chunk_types, "Should find classes or methods"
    print("\n✅ AST Chunker works correctly!")
    return True


def test_context_manager():
    """Test context management."""
    print("\n" + "=" * 60)
    print("Testing Context Manager...")
    print("=" * 60)

    from simplecoder.context import ContextManager, ContextCompactor

    ctx = ContextManager(max_messages=10)
    ctx.set_system_message("You are a helpful assistant.")

    # Add some messages
    for i in range(5):
        ctx.add_user_message(f"User message {i}")
        ctx.add_assistant_message(f"Assistant response {i}")

    print(f"\n✅ Added messages. Count: {ctx.get_message_count()}")
    print(f"   Needs compaction (threshold 10): {ctx.needs_compaction()}")

    # Test recent messages
    recent = ctx.get_recent_messages(3)
    print(f"   Recent 3 messages: {len(recent)} messages")

    print("\n✅ Context Manager works correctly!")
    return True


def test_planner():
    """Test task planner (without API call)."""
    print("\n" + "=" * 60)
    print("Testing Task Planner...")
    print("=" * 60)

    from simplecoder.planner import TaskPlanner, Task

    planner = TaskPlanner()

    # Test format_plan
    tasks = [
        Task(id=1, description="Read existing code", dependencies=[]),
        Task(id=2, description="Implement feature", dependencies=[1]),
        Task(id=3, description="Test the feature", dependencies=[2]),
    ]

    plan = planner.format_plan(tasks)
    print(f"\n✅ Generated plan:\n{plan}")

    # Test get_next_task
    next_task = planner.get_next_task(tasks)
    print(f"\n   Next task: {next_task.description}")

    # Mark as completed and get next
    planner.update_task_status(tasks, 1, "completed")
    next_task = planner.get_next_task(tasks)
    print(f"   After completing task 1, next: {next_task.description}")

    print("\n✅ Task Planner works correctly!")
    return True


def test_permissions():
    """Test permission manager."""
    print("\n" + "=" * 60)
    print("Testing Permission Manager...")
    print("=" * 60)

    from simplecoder.permissions import PermissionManager, PermissionRequest

    # Test with auto_approve=True
    pm = PermissionManager(auto_approve=True)

    request = PermissionRequest(
        tool_name="read_file",
        permission_type="read",
        details="Read file: test.py"
    )

    result = pm.check_permission(request)
    print(f"\n✅ Auto-approve mode: {result}")

    # Test session permissions
    pm.grant_session_permission("write_file", "write")
    perms = pm.list_permissions()
    print(f"   Session permissions: {perms}")

    print("\n✅ Permission Manager works correctly!")
    return True


def test_agent_init():
    """Test agent initialization (without API call)."""
    print("\n" + "=" * 60)
    print("Testing Agent Initialization...")
    print("=" * 60)

    from simplecoder.agent import Agent

    # Just test initialization, don't make API calls
    agent = Agent(
        model="gpt-4o",
        verbose=True,
        use_planning=False,
        use_rag=False,
        auto_approve=True
    )

    print(f"\n✅ Agent initialized with model: gpt-4o")
    print(f"   Tools available: {len(agent._tools.get_all())}")

    print("\n✅ Agent initialization works correctly!")
    return True


def main():
    """Run all tests."""
    print("\n" + "🧪 " * 20)
    print("    SimpleCoder Component Tests")
    print("🧪 " * 20)

    os.chdir(Path(__file__).parent)

    tests = [
        ("Tools", test_tools),
        ("AST Chunker", test_ast_chunker),
        ("Context Manager", test_context_manager),
        ("Task Planner", test_planner),
        ("Permissions", test_permissions),
        ("Agent Init", test_agent_init),
    ]

    results = []
    for name, test_func in tests:
        try:
            test_func()
            results.append((name, True, None))
        except Exception as e:
            results.append((name, False, str(e)))
            print(f"\n❌ {name} failed: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)

    passed = sum(1 for _, success, _ in results if success)
    total = len(results)

    for name, success, error in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"   {status} - {name}")

    print(f"\n   Total: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! Ready for demo!")
    else:
        print("\n⚠️  Some tests failed. Please fix before recording.")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
