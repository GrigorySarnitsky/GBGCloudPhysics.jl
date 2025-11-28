# Development tips

On this page, we provide tips and guidelines for developing `GBGCloudPhysics.jl`.

## General points

Aim for a code that is self-explanatory without comments. For that

* Prefer full, descriptive names, especially in the public API, see [Naming and Unicode](##Naming and Unicode). 
* Divide the code:  short and focused functions and modules.
* Write expressive, compact code that .
* Avoid side-effects and mutability. Familiarity with functional programming helps a lot.
* Docstrings, t

## Naming and Unicode

**General naming**

* Functions, constants and variables: `lowercase` or `lowercase_with_underscores`.
* Types and modules: `CamelCase`.

## Docstrings

Docstrings

## Markdown tips

## Working with GitHub

## Performance

But basically there is one rule: do not use global variables. All the arguments to the 