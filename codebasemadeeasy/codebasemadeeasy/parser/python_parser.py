
import ast


# ==========================================================
# CODE VISITOR
# ==========================================================

class CodeVisitor(ast.NodeVisitor):

    def __init__(self):
        self.imports = []
        self.functions = []
        self.classes = []
        self.inheritance = []
        self.calls = []
        self.variables = []

        self.current_class = None
        self.current_function = None

    # ======================================================
    # IMPORT
    # ======================================================

    def visit_Import(self, node):
        for name in node.names:
            self.imports.append({
                "module": name.name,
                "line": node.lineno,
            })

        self.generic_visit(node)

    # ======================================================
    # FROM IMPORT
    # ======================================================

    def visit_ImportFrom(self, node):
        if node.module:
            imported_names = [
                name.name for name in node.names
            ]

            self.imports.append({
                "module": node.module,
                "names": imported_names,
                "level": node.level,
                "line": node.lineno,
            })

        self.generic_visit(node)

    # ======================================================
    # CLASS
    # ======================================================

    def visit_ClassDef(self, node):
        class_info = {
            "name": node.name,
            "line": node.lineno,
            "end_line": getattr(
                node, "end_lineno", node.lineno
            ),
            "methods": [],
            "bases": [],
            "decorators": len(node.decorator_list),
            "is_async": False,
        }

        # Inheritance
        for base in node.bases:
            if isinstance(base, ast.Name):
                parent = base.id

            elif isinstance(base, ast.Attribute):
                parent = base.attr

            else:
                # Complex expressions such as generic bases
                # are not resolved by this simple parser.
                continue

            class_info["bases"].append(parent)

            self.inheritance.append({
                "child": node.name,
                "parent": parent,
                "line": node.lineno,
            })

        self.classes.append(class_info)

        previous_class = self.current_class
        self.current_class = node.name

        # Visit class body, recording methods separately.
        for child in node.body:
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef),
            ):
                metrics = calculate_function_metrics(child)

                method = {
                    "name": child.name,
                    "line": child.lineno,
                    "end_line": getattr(
                        child, "end_lineno", child.lineno
                    ),
                    "loc": calculate_loc(child),
                    "parameters": count_parameters(child),
                    "complexity": calculate_complexity(child),
                    "nesting_depth": metrics["nesting_depth"],
                    "return_count": metrics["return_count"],
                    "decorators": len(child.decorator_list),
                    "is_async": isinstance(
                        child, ast.AsyncFunctionDef
                    ),
                }

                class_info["methods"].append(method)

                # Visit the body to extract calls and variables.
                self.visit(child)

            else:
                self.visit(child)

        class_info["method_count"] = len(class_info["methods"])

        self.current_class = previous_class

    # ======================================================
    # FUNCTION
    # ======================================================

    def visit_FunctionDef(self, node):
        previous_function = self.current_function
        self.current_function = node.name

        metrics = calculate_function_metrics(node)

        function_info = {
            "name": node.name,
            "line": node.lineno,
            "end_line": getattr(
                node, "end_lineno", node.lineno
            ),
            "loc": calculate_loc(node),
            "parameters": count_parameters(node),
            "complexity": calculate_complexity(node),
            "nesting_depth": metrics["nesting_depth"],
            "return_count": metrics["return_count"],
            "decorators": len(node.decorator_list),
            "is_async": False,
            "class": self.current_class,
        }

        if self.current_class is None:
            self.functions.append(function_info)

        self.generic_visit(node)
        self.current_function = previous_function

    # ======================================================
    # ASYNC FUNCTION
    # ======================================================

    def visit_AsyncFunctionDef(self, node):
        previous_function = self.current_function
        self.current_function = node.name

        metrics = calculate_function_metrics(node)

        function_info = {
            "name": node.name,
            "line": node.lineno,
            "end_line": getattr(
                node, "end_lineno", node.lineno
            ),
            "loc": calculate_loc(node),
            "parameters": count_parameters(node),
            "complexity": calculate_complexity(node),
            "nesting_depth": metrics["nesting_depth"],
            "return_count": metrics["return_count"],
            "decorators": len(node.decorator_list),
            "is_async": True,
            "class": self.current_class,
        }

        if self.current_class is None:
            self.functions.append(function_info)

        self.generic_visit(node)
        self.current_function = previous_function

    # ======================================================
    # VARIABLE ASSIGNMENT
    # Example: service = UserService()
    # ======================================================

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call):
            call = node.value

            if isinstance(call.func, ast.Name):
                class_name = call.func.id

                # Heuristic: capitalized names may be classes.
                if class_name and class_name[0].isupper():
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            self.variables.append({
                                "name": target.id,
                                "type": class_name,
                                "line": node.lineno,
                                "function": self.current_function,
                                "class": self.current_class,
                            })

        self.generic_visit(node)

    # ======================================================
    # CALL
    # ======================================================

    def visit_Call(self, node):
        call_name = None
        receiver = None
        is_constructor = False

        # Direct call: function()
        if isinstance(node.func, ast.Name):
            call_name = node.func.id

            if call_name and call_name[0].isupper():
                is_constructor = True

        # Attribute call: object.method()
        elif isinstance(node.func, ast.Attribute):
            call_name = node.func.attr

            if isinstance(node.func.value, ast.Name):
                receiver = node.func.value.id

            elif isinstance(node.func.value, ast.Attribute):
                receiver = node.func.value.attr

        if call_name is not None:
            self.calls.append({
                "name": call_name,
                "receiver": receiver,
                "line": node.lineno,
                "caller": self.current_function,
                "caller_class": self.current_class,
                "is_constructor": is_constructor,
            })

        self.generic_visit(node)


# ==========================================================
# SCOPE-AWARE AST WALK
# Excludes nested functions and classes from the current scope.
# ==========================================================

def iter_scope_nodes(node):
    yield node

    for child in ast.iter_child_nodes(node):
        if isinstance(
            child,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
            ),
        ):
            continue

        yield from iter_scope_nodes(child)


# ==========================================================
# FUNCTION-LEVEL STATIC METRICS
# ==========================================================

def calculate_function_metrics(node):
    """
    Return custom AST-based metrics for a function or method.

    nesting_depth:
        Maximum nested control-flow depth.

    return_count:
        Number of return statements in this scope.

    Nested functions, lambdas, and classes are excluded.
    """
    nesting_depth = 0
    return_count = 0

    control_flow_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        ast.With,
        ast.AsyncWith,
        ast.ExceptHandler,
        ast.Match,
    )

    def visit(current, depth, is_root=False):
        nonlocal nesting_depth, return_count

        if not is_root and isinstance(
            current,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
            ),
        ):
            return

        if isinstance(current, ast.Return):
            return_count += 1

        next_depth = depth

        if isinstance(current, control_flow_nodes):
            next_depth += 1
            nesting_depth = max(
                nesting_depth, next_depth
            )

        for child in ast.iter_child_nodes(current):
            visit(child, next_depth)

    visit(node, 0, is_root=True)

    return {
        "nesting_depth": nesting_depth,
        "return_count": return_count,
    }


# ==========================================================
# LINES OF CODE
# ==========================================================

def calculate_loc(node):
    start = getattr(node, "lineno", 1)
    end = getattr(node, "end_lineno", start)
    return end - start + 1


# ==========================================================
# PARAMETER COUNT
# ==========================================================

def count_parameters(node):
    args = node.args

    count = len(args.posonlyargs)
    count += len(args.args)
    count += len(args.kwonlyargs)

    if args.vararg is not None:
        count += 1

    if args.kwarg is not None:
        count += 1

    return count


# ==========================================================
# CUSTOM CYCLOMATIC COMPLEXITY
# ==========================================================

def calculate_complexity(node):
    """
    Calculate a custom cyclomatic-complexity approximation.

    This is not Radon's result. Radon complexity is stored separately
    in the graph as radon_complexity.
    """
    complexity = 1

    decision_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.ExceptHandler,
        ast.IfExp,
        ast.comprehension,
    )

    for child in iter_scope_nodes(node):
        if isinstance(child, decision_nodes):
            complexity += 1

        elif isinstance(child, ast.BoolOp):
            complexity += len(child.values) - 1

    return complexity


# ==========================================================
# PARSE FILE
# ==========================================================

def parse_file(file_path):
    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as file:
        source_code = file.read()

    tree = ast.parse(source_code)
    visitor = CodeVisitor()
    visitor.visit(tree)

    total_loc = len(source_code.splitlines())

    return {
        "loc": total_loc,
        "imports": visitor.imports,
        "functions": visitor.functions,
        "classes": visitor.classes,
        "calls": visitor.calls,
        "inheritance": visitor.inheritance,
        "variables": visitor.variables,
    }
