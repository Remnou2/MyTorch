##
## EPITECH PROJECT, 2023
## make file
## File description:
## makes stuff
##

NAME		=	my_torch_analyzer
GENERATOR	=	my_torch_generator

all: $(NAME)

analyzer: $(NAME)

$(NAME):
	python3 -m venv .venv
	./.venv/bin/pip install -r requirements.txt
	./.venv/bin/pyinstaller analyzer/main.py -F -n $(NAME)
	mv ./dist/$(NAME) ./

generator: $(GENERATOR)

$(GENERATOR):
	python3 -m venv .venv
	./.venv/bin/pip install -r requirements.txt
	./.venv/bin/pyinstaller generator/main.py -F -n $(GENERATOR)
	mv ./dist/$(GENERATOR) ./

clean:
	find . -type f -name '*.pyc' -delete

fclean:	clean
	$(RM) $(NAME) $(GENERATOR)
	$(RM) -rf build dist .venv
	$(RM) -f *.spec

re:	fclean all

.PHONY: all analyzer generator clean fclean re
